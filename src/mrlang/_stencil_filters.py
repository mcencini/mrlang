"""Correspondence for centred convolutions and learned CPU penalties."""

from __future__ import annotations

import itertools

import torch
from torch import nn

from ._stencil_operators import _Routes


def _filter(
    x,
    w,
    *,
    axes,
    padding,
    groups=1,
    stride=None,
    dilation=None,
    mode="zeros",
    bias=None,
    adjoint=False,
):
    """Cross-correlation on selected spatial axes, keeping batch fixed."""
    if x.device.type != "cpu" or w.device.type != "cpu" or x.dtype != w.dtype:
        raise ValueError("use CPU input and filter with matching dtype")
    rank = x.ndim - 2
    outputs, local, *shape = w.shape
    inputs = groups * local
    if len(axes) != len(shape) or x.size(1) != (outputs if adjoint else inputs):
        raise ValueError("unexpected rank or channels")
    edges = {"zeros": "zero", "circular": "periodic", "replicate": "clamp"}
    if mode not in edges or isinstance(padding, str):
        raise ValueError("choose numeric zero, circular or replicate padding")
    stride = stride or (1,) * len(shape)
    dilation = dilation or (1,) * len(shape)
    steps = [1] * (rank + 1)
    boundary = ["zero"] * (rank + 1)
    for k, a in enumerate(axes):
        if 2 * padding[k] != dilation[k] * (shape[k] - 1):
            raise ValueError("need a centred, same-size stencil before decimation")
        if mode == "circular" and padding[k] > x.size(2 + a):
            raise ValueError("circular padding spans more than one period")
        steps[a + 1] = stride[k]
        boundary[a + 1] = edges[mode]
    offsets, routes = [], []
    for out, inp, *q in itertools.product(*(range(n) for n in w.shape)):
        offset = [0] * (rank + 1)
        for k, a in enumerate(axes):
            offset[a + 1] = dilation[k] * q[k] - padding[k]
        channel = inp + (out // (outputs // groups)) * local
        routes.append((out, channel, len(routes)))
        offsets.append(tuple(offset))
    stage = _Routes(
        (inputs, outputs), tuple(offsets), tuple(routes), tuple(boundary), tuple(steps)
    )
    data = x.transpose(0, 1)
    y = stage.apply(data, w.flatten(), tuple(data.shape[1:]), adjoint)
    if bias is not None:
        y = y + bias.reshape(outputs, *(1,) * (rank + 1))
    return y.transpose(0, 1).contiguous()


class Convolution(nn.Module):
    def __init__(self, op, frames=False):
        super().__init__()
        self.op = op
        self.frames = frames

    def forward(self, x):
        first = self.op.space if self.frames else self.op
        time = self.op.time if self.frames else None
        rank = len(first.kernel_size)
        if x.ndim != rank + 2 + int(time is not None):
            raise ValueError("expected batch, channels and spatial axes")
        y = self._run(first, x, range(x.ndim - rank - 2, x.ndim - 2))
        return y if time is None else self._run(time, y, (0,))

    @staticmethod
    def _run(op, x, axes):
        return _filter(
            x,
            op.weight,
            axes=axes,
            padding=op.padding,
            groups=op.groups,
            stride=op.stride,
            dilation=op.dilation,
            mode=op.padding_mode,
            bias=op.bias,
        )


class LearnedPotential(nn.Module):
    """WCRR applied on complete CPU volumes using generated filter adjoints."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def _run(self, x, sigma, energy, gradient):
        if x.ndim != 5 or x.dtype != torch.float32 or x.device.type != "cpu":
            raise ValueError("use real CPU f32 batch, channels and three axes")
        if self.net.beta.device.type != "cpu":
            raise ValueError("expected a CPU model")
        net = self.net
        beta, scale = net._levels(x, sigma)
        turns = len(net._turns)
        total, slope = 0.0, 0.0
        kw = dict(axes=(0, 1, 2), padding=(net._pad,) * 3)
        for bank in net._oriented(net._weights()):
            z = x
            for w in bank:
                z = _filter(z, w, **kw)
            potential, g = net._potential(z, beta, scale, energy)
            if energy:
                total = total + potential.sum((1, 2, 3, 4), dtype=torch.float64) / turns
            if gradient:
                for w in reversed(bank):
                    g = _filter(g, w, **kw, adjoint=True)
                slope = slope + g / turns
        return total, slope

    def both(self, x, sigma):
        return self._run(x, sigma, True, True)

    def energy(self, x, sigma):
        return self._run(x, sigma, True, False)[0]

    def gradient(self, x, sigma):
        return self._run(x, sigma, False, True)[1]
