"""Two parts of an encoding on one card, against the whole encoding on it."""

import sys

import mrlang as mr
import torch

where = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
worst = 0.0


def rand(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(where)


def off(a, b):
    return float((a - b).norm() / b.norm())


def make_exact(A):
    """The same samples gridded tightly, or None for a Cartesian encoding."""
    T, C = A._factors()[:2]
    if type(T).__name__ != "NUFFT":
        return None
    finer = mr.NUFFT(T.traj, T.ishape, basis=T.basis, tolerance=1e-6, upsampling=2.0)
    return finer @ C


n, coils = 48, 5
maps, flat = rand(coils, n, n, n), rand(coils, n, n)
traj = (torch.rand(600, 64, 3, generator=torch.Generator().manual_seed(1)) - 0.5) * n
traj, plane = traj.to(where), traj[..., :2].contiguous().to(where)
basis = torch.linalg.qr(rand(6, 4, seed=4).real.cpu())[0].T.contiguous().to(where)
small = rand(coils, 8, 8, 8, seed=6)
mask = (rand(n, n, n, seed=3).real > 0).float()
cases = {
    "cartesian 3-D": (maps, lambda c: mr.Sense(c, mask=mask)),
    "radial 2-D": (flat, lambda c: mr.Sense(c, traj=plane)),
    "radial 3-D": (maps, lambda c: mr.Sense(c, traj=traj)),
    "radial 3-D rank 4": (
        maps,
        lambda c: mr.Sense(c, traj=traj.reshape(6, 100, 64, 3), basis=basis),
    ),
    "radial 3-D rank 4, coil kernels": (
        small,
        lambda c: mr.Sense(
            c,
            (4, n, n, n),
            traj=traj.reshape(6, 100, 64, 3),
            basis=basis,
            kernels=True,
        ),
    ),
    "cartesian 3-D, coil kernels": (
        small,
        lambda c: mr.Sense(c, (n, n, n), mask=mask, kernels=True),
    ),
}
for name, (c, make) in cases.items():
    A = make(c)
    D = mr.distribute(A, devices=[where] * 2)
    x, y = rand(*A.ishape, seed=7), rand(*A.oshape, seed=8)
    b = A.H(y)
    errors = (
        off(D(x), D.share(A(x))),
        off(D.H(D.share(y)), b),
        off(D.N(x), A.N(x)),
        off(mr.cg(D.N, b, iters=4, lam=0.1), mr.cg(A.N, b, iters=4, lam=0.1)),
    )
    worst = max(worst, *errors)
    exact = make_exact(A)
    if exact is not None:  # both, against gridding there and back
        true = exact.H(exact(x))
        name += f" [N off gridding: {off(A.N(x), true):.1e}, {off(D.N(x), true):.1e}]"
    print(
        f"{name:32s} A, A^H, N, cg: "
        + " ".join(f"{e:.1e}" for e in errors)
        + (" function divided" if D._makers else "")
    )
print("agrees" if worst < 5e-3 else "DOES NOT AGREE")
