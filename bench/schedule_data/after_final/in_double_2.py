"""N of coils and a volume off the grid, with the library's gridding kernel, all sums and
transforms in complex128.  The places of the samples are rounded as the library rounds them
(nufft_points.cuh, `placed`), so that only the arithmetic behind them differs."""
import ctypes, math, pathlib, re
import torch

INC = pathlib.Path("runtime/cuda/nufft_kernel_125.inc").read_text()


def poly(w, dev):
    part = re.split(rf"constexpr \(w=={w}\)", INC)[1].split("constexpr (w==")[0]
    rows = re.findall(r"constexpr FLT c\d+\[\] = \{([^}]*)\}", part)
    return torch.tensor([[float(v) for v in r.split(",")] for r in rows], dtype=torch.float32).double().to(dev)


def down(v):
    """A double to the next float32 below or at it."""
    f = v.float()
    return torch.where(f.double() > v, torch.nextafter(f, torch.full_like(f, -math.inf)), f).double()


def grid(points):
    """The fine grid (z, y, x) and the kernel's transform, whoever runs the transforms."""
    lib, size = points.lib, (ctypes.c_int64 * 3)()
    if lib.mrlang_cuda_nufft_plan(points.handle, None, None) < 0 or not lib.mrlang_cuda_nufft_grid(points.handle, size):
        raise RuntimeError("no grid is told for these samples")
    lines = [torch.empty(n // 2 + 1) for n in points.given[1]]
    for axis, line in enumerate(lines):
        if lib.mrlang_cuda_nufft_kernel(points.handle, 2 - axis, ctypes.c_void_p(line.data_ptr())):
            raise RuntimeError("no transform of the kernel")
    return tuple(size), lines


class Doubled:
    def __init__(self, maps, traj, spatial, points, w):
        self.maps, self.n, self.w = maps, spatial, w
        self.fine, lines = grid(points)
        dev, self.count = maps.device, traj[..., 0].numel()
        k = traj.reshape(-1, 3).float()
        c, self.at, self.ker = poly(w, dev), [], []
        for d in range(3):  # x first
            n, F = spatial[2 - d], self.fine[2 - d]
            turn = torch.tensor(2 * math.pi / n, dtype=torch.float32, device=dev)
            r = (k[:, d] * turn).double() * float(torch.tensor(1 / (2 * math.pi), dtype=torch.float32)) + 0.5
            r = r.float().double()
            at = down(down(r - r.floor()) * F)
            start = (at.float() - w * 0.5).ceil().double()
            z = (2 * (start - at).float().double() + (w - 1)).float().double()
            v = c[-1].expand(self.count, w)
            for row in reversed(c[:-1]):
                v = row + z[:, None] * v
            self.ker.append(v)
            self.at.append((start[:, None].long() + torch.arange(w, device=dev)) % F)
        by, self.to = None, []
        for n, F, line in zip(spatial, self.fine, lines):
            far = torch.arange(n, device=dev) - n // 2
            v = line.to(dev).double()[far.abs()]
            self.to.append(far % F)
            by = v if by is None else by[..., None] * v
        self.by = 1 / (by * math.sqrt(math.prod(spatial)))

    def some(self, step=100_000):
        F = self.fine
        for a in range(0, self.count, step):
            s = slice(a, a + step)
            (x, y, z), (kx, ky, kz) = [v[s] for v in self.at], [v[s] for v in self.ker]
            at = (z[:, :, None, None] * F[1] + y[:, None, :, None]) * F[2] + x[:, None, None, :]
            yield s, at.reshape(len(x), -1), (kz[:, :, None, None] * ky[:, None, :, None] * kx[:, None, None, :]).reshape(len(x), -1)

    def adjoint(self, y):
        """Samples (coils, count) to the image, with the coils."""
        out, ix = 0, torch.meshgrid(*self.to, indexing="ij")
        for m, one in zip(self.maps, y.reshape(len(self.maps), -1)):
            back = torch.zeros(math.prod(self.fine), dtype=torch.complex128, device=y.device)
            for s, at, ker in self.some():
                back.index_add_(0, at.view(-1), (one[s].to(torch.complex128)[:, None] * ker).view(-1))
            back = torch.fft.ifftn(back.view(self.fine), norm="forward")
            out = out + back[ix] * self.by * m.to(torch.complex128).conj()
        return out

    def __call__(self, x):
        out, x = 0, x.to(torch.complex128)
        ix = torch.meshgrid(*self.to, indexing="ij")
        for m in self.maps:
            m = m.to(torch.complex128)
            g = torch.zeros(self.fine, dtype=torch.complex128, device=x.device)
            g[ix] = x * m * self.by
            g = torch.fft.fftn(g).view(-1)
            back = torch.zeros_like(g)
            for s, at, ker in self.some():
                v = (g[at] * ker).sum(1)
                back.index_add_(0, at.view(-1), (v[:, None] * ker).view(-1))
            del g
            back = torch.fft.ifftn(back.view(self.fine), norm="forward")
            out = out + back[ix] * self.by * m.conj()
        return out
