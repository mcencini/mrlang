"""Finite Jacobi updates on slabs using the generated stencil operator."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.distributed as dist

from ._distributed import Part, _Enter
from ._stencil import _ELEMENT, _REAL, _offset, on_one, stencil


class StencilSteps(NamedTuple):
    """Owned result, forward halo collectives and payloads, and stencil work."""

    x: torch.Tensor
    field_exchanges: int
    weight_exchanges: int
    sent_bytes: int
    received_bytes: int
    evaluated_sites: int


class _Swap(torch.autograd.Function):
    """Exchange packed rows. Reverse swaps the split lists and direction."""

    @staticmethod
    def forward(ctx, rows, send, receive, group):
        ctx.transfer = receive, send, group
        result = rows.new_empty(sum(receive), *rows.shape[1:])
        wire = rows.resolve_conj().resolve_neg().contiguous()
        target = result
        if rows.is_complex():
            wire, target = torch.view_as_real(wire), torch.view_as_real(result)
        # Blocking completion owns the send buffers until Gloo has finished.
        dist.all_to_all_single(target, wire, receive, send, group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        return _Swap.apply(grad, *ctx.transfer), None, None, None


def _window(owner, n, left, right, wrap, depth, device="cpu"):
    """Conservative interval in global order, possibly crossing the seam."""
    lo, hi = owner.start - depth * left, owner.stop + depth * right
    if not wrap:
        lo, hi = max(0, lo), min(n, hi)
    # A huge reach needs the entire axis only once. Never allocate in
    # proportion to an offset or cast an unbounded product to int64.
    if hi - lo >= n:
        return torch.arange(n, device=device)
    return torch.arange(lo, hi, device=device).remainder_(n)


def _positions(rows, owner):
    return torch.where((rows >= owner.start) & (rows < owner.stop))[0]


def _exchange(x, owners, windows, rank, group):
    """All owners send only the requested remote rows, including distant peers."""
    own, rows = owners[rank], windows[rank]
    send, receive, gather = [], [], []
    # Reassemble the local rows followed by the remote rows in window order.
    order = torch.empty_like(rows)
    at = len(x)
    for peer, (other, needed) in enumerate(zip(owners, windows, strict=True)):
        here = _positions(rows, other)
        if rank == peer:
            order[here] = rows[here] - own.start
            send.append(0)
            receive.append(0)
            continue
        take = needed[_positions(needed, own)] - own.start
        gather.append(take)
        send.append(len(take))
        receive.append(len(here))
        order[here] = torch.arange(at, at + len(here), device="cpu")
        at += len(here)
    # Keep even zero-length sends in the graph. The transpose must run on
    # every rank, including endpoints of a one-sided update.
    outgoing = x.index_select(0, torch.cat(gather))
    incoming = _Swap.apply(outgoing, send, receive, group)
    slab = torch.cat((x, incoming)).index_select(0, order)
    return slab, outgoing.nbytes, incoming.nbytes


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _description(x, w, offsets, boundary, steps, block, order, distributed):
    if order != "jacobi":
        raise ValueError("stencil_steps requires synchronous Jacobi updates")
    if not _integer(steps) or steps < 0 or not _integer(block) or block < 1:
        raise ValueError(
            "expected nonnegative integer steps and positive integer block"
        )
    if (
        not all(
            isinstance(t, torch.Tensor) and t.numel() and on_one(x, t) for t in (x, w)
        )
        or not x.ndim
    ):
        raise ValueError(
            "need nonempty strided fields and weights on one processor or card"
        )
    if x.dtype not in _ELEMENT or w.dtype not in (x.dtype, _REAL.get(x.dtype, x.dtype)):
        raise ValueError("need f32/f64 real or complex fields and compatible weights")
    shifts = tuple(tuple(_offset(d) for d in row) for row in offsets)
    edges = tuple(boundary)
    if not shifts or any(len(row) != x.ndim for row in shifts):
        raise ValueError("need full-rank offsets")
    if len(edges) != x.ndim or any(
        b not in ("periodic", "clamp", "zero") for b in edges
    ):
        raise ValueError("choose periodic, clamp or zero per axis")
    if w.shape not in ((len(shifts),), (len(shifts), *x.shape)):
        raise ValueError("weights need a value per term or per term and owned site")
    if distributed and x.device.type != "cpu":
        raise ValueError("distributed stencil_steps runs on processors")
    if distributed and torch.autograd.forward_ad._current_level >= 0:
        raise ValueError("distributed stencil_steps supports reverse mode only")
    # Constant weights are replicated. Check values before summing gradients.
    shared = w.detach().tolist() if distributed and w.ndim == 1 else None
    return (
        shifts,
        edges,
        steps,
        block,
        tuple(x.shape[1:]),
        x.dtype,
        w.dtype,
        w.ndim,
        shared,
        x.requires_grad,
        w.requires_grad,
        torch.is_grad_enabled(),
    )


def stencil_steps(
    field,
    weights,
    offsets,
    *,
    boundary,
    steps,
    block=1,
    parts=1,
    group=None,
    order="jacobi",
) -> StencilSteps:
    """Apply a fixed scalar stencil for exactly ``steps`` synchronous updates.

    The new value at p is the sum of weights[t,p] * old[p + offsets[t]].
    Use one offset tuple per term and periodic, clamp or zero per axis.
    ``block`` controls how many updates share one expanded input halo.
    The update rule and timestep, if any, must already be in the weights.

    By default the field is whole. Set parts to simulate balanced
    first-axis slabs and return the whole result. Alternatively, supply
    an explicit Gloo group and only this rank's rows, from floor(n*r/P)
    to floor(n*(r+1)/P). Return only the owned rows in .x. Weights are
    local (terms, *field.shape) or identical (terms,) on all ranks.
    Every rank must participate in the same forward and reverse calls,
    with matching gradient requests and an available stencil bundle
    or compiler. Distributed forward AD is unsupported.

    .sent_bytes and .received_bytes count forward tensor payloads only,
    excluding metadata and local copies. Single-process counts sum over
    simulated ranks. .evaluated_sites includes discarded halo outputs.
    """
    if group is not None and dist.get_backend(group) != "gloo":
        raise ValueError("stencil_steps requires a CPU Gloo group")
    rank = 0 if group is None else dist.get_rank(group)
    count = parts if group is None else dist.get_world_size(group)
    try:
        if not _integer(parts) or parts < 1 or (group is not None and parts != 1):
            raise ValueError("use positive parts or an explicit group separately")
        info = _description(
            field, weights, offsets, boundary, steps, block, order, group is not None
        )
        local = None, info, len(field)
    except (ValueError, TypeError, RuntimeError) as error:
        if group is None:
            raise
        local = str(error), None, 0
    if group is not None:
        # Agree on the collective schedule before any rank enters a data
        # exchange. A local descriptor error also reaches all other ranks.
        known = [None] * count
        # Gloo writes gathered descriptors on a worker thread outside
        # any inference_mode scope in the caller.
        with torch.inference_mode(False):
            dist.all_gather_object(known, local, group=group)
        for error, _, _ in known:
            if error is not None:
                raise ValueError(error)
        if any(desc != local[1] for _, desc, _ in known):
            raise ValueError("ranks disagree on the stencil or update schedule")
        n = sum(size for _, _, size in known)
    else:
        n = len(field)
    owners = [Part(i, count).range(n) for i in range(count)]
    if group is not None and any(
        owner.stop - owner.start != entry[2]
        for owner, entry in zip(owners, known, strict=True)
    ):
        raise ValueError(
            "the supplied rows do not follow the balanced ownership ranges"
        )
    shifts, edges = local[1][:2]
    periodic = tuple(b == "periodic" for b in edges)
    clamp = tuple(b == "clamp" for b in edges)
    left = max(0, -min(d[0] for d in shifts))
    right = max(0, max(d[0] for d in shifts))
    exchange = count > 1 and bool(left or right)
    ranks = range(count) if group is None else [rank]
    sent = received = work = 0

    def windows(depth):
        return [
            _window(o, n, left, right, periodic[0], depth, field.device) for o in owners
        ]

    def slabs(x, rows):
        nonlocal sent, received
        if group is None:
            size = (sum(map(len, rows)) - n) * math.prod(x.shape[1:]) * x.element_size()
            sent += size
            received += size
            return [x.index_select(0, r) for r in rows]
        if not exchange or sum(map(len, rows)) == n:
            return [x]
        expanded, outbound, inbound = _exchange(x, owners, rows, rank, group)
        sent += outbound
        received += inbound
        return [expanded]

    if not steps:
        return StencilSteps(field.clone(), 0, 0, 0, 0, 0)
    width = min(block, steps)
    shared = weights.ndim == 1
    if shared:
        if group is not None:
            weights = _Enter.apply(weights, group)
    else:
        # A coefficient belongs to its output, so its halo is one update
        # shallower. Exchange once and reuse across every time block.
        regions = windows(width - 1)
        coefficients = slabs(weights.movedim(1, 0), regions)
    x = field
    rounds = 0
    for start in range(0, steps, width):
        depth = min(width, steps - start)
        current = windows(depth)
        previous = slabs(x, current)
        results = []
        for j, i in enumerate(ranks):
            z, rows = previous[j], current[i]
            w = weights
            for k in reversed(range(depth)):
                target = _window(
                    owners[i], n, left, right, periodic[0], k, field.device
                )
                take = (target - rows[0]).remainder(n)
                if not shared:
                    at = (target - regions[i][0]).remainder(n)
                    values = coefficients[j].index_select(0, at)
                    # Only the next valid region reads coefficients. The
                    # existing generated kernel also visits the outer fringe.
                    w = values.new_zeros(len(rows), *values.shape[1:])
                    w.index_copy_(0, take, values)
                    w = w.movedim(0, 1)
                work += z.numel()
                z = stencil(z, w, shifts, periodic, clamp=clamp).index_select(0, take)
                rows = target
            results.append(z)
        x = torch.cat(results) if group is None and count > 1 else results[0]
        rounds += 1
    return StencilSteps(
        x,
        rounds if exchange else 0,
        int(bool(exchange and not shared and width > 1)),
        sent,
        received,
        work,
    )
