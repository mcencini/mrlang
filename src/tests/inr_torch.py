"""The network of ``mr.INR`` in plain PyTorch, as one would write it there: the eight
nodes around every voxel are looked up and weighted, and PyTorch records it all."""

import math

import torch


class Reference:
    """``image(theta)`` for the settings of an ``mr.INR``."""

    def __init__(self, inr, device="cpu"):
        self.inr, s = inr, inr._sizes
        self.shape, self.features = tuple(s["shape"]), s["features"]
        self.nodes, at = [], 0
        for g in inr.grids:
            along = (g[2] + 8) // 8
            lines = (g[0] + 1) * (g[1] + 1) * along
            hashed = lines > s["slots"]
            self.nodes.append((g, along, hashed, at))
            at += min(lines, s["slots"]) * 8 * self.features
        self.device = device

    def _corners(self, g, axis, n):
        at = (torch.arange(n, dtype=torch.float64) + 0.5) * g[axis] / n
        cell = at.long().clamp(max=g[axis] - 1)
        view = [1, 1, 1]
        view[axis] = -1
        cell, part = cell.view(view), (at - cell).float().view(view)
        return (cell.to(self.device), (1 - part).to(self.device)), (
            (cell + 1).to(self.device),
            part.to(self.device),
        )

    def encode(self, theta):
        """(voxels, levels x features)"""
        found, F = [], self.features
        for g, along, hashed, start in self.nodes:
            axes = [self._corners(g, a, n) for a, n in enumerate(self.shape)]
            level = 0
            for z, wz in axes[0]:
                for y, wy in axes[1]:
                    for x, wx in axes[2]:
                        if hashed:
                            h = (x // 8 * 73856093) ^ (y * 19349663) ^ (z * 83492791)
                            line = h & (self.inr._sizes["slots"] - 1)
                        else:
                            line = (z * (g[1] + 1) + y) * along + x // 8
                        at = start + line * 8 * F + x % 8
                        at = at.unsqueeze(-1) + 8 * torch.arange(F, device=self.device)
                        level = level + (wz * wy * wx).unsqueeze(-1) * theta[at]
            found.append(level)
        return torch.cat(found, -1).reshape(-1, len(found) * F)

    def layers(self, v, theta):
        shapes = self.inr.layers()
        for k, (at, a, b) in enumerate(shapes):
            w = theta[at : at + a * b].view(a, b)
            v = v @ w + theta[at + a * b : at + (a + 1) * b]
            if k + 1 < len(shapes):
                v = torch.relu(v)
        return v

    def __call__(self, theta):
        v = self.layers(self.encode(theta), theta)
        x = torch.view_as_complex(v.view(len(v), -1, 2).contiguous())
        return self.inr.scale * x.T.reshape(self.inr.oshape)


def close(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), math.ulp(1.0))
