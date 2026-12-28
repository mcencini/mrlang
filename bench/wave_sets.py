"""Wave encoding with several sets of coil maps: A, A.H, A.N and CG.

    python bench/wave_sets.py small|2d|3d KEEP [BUDGET ...]"""

import sys

import mrlang as mr
import torch
from on_card import DEVICE, dot, kept, measured, plans, rel

what, keep, budgets = sys.argv[1], sys.argv[2], sys.argv[3:] or ["none"]


def case(shape, over, coils, sets, centred=True, regular=False, seed=179):
    g = torch.Generator().manual_seed(seed)

    def cplx(*s):
        return torch.randn(*s, dtype=torch.complex64, generator=g)

    wide = (*shape[:-1], over)
    maps = cplx(max(sets, 1), coils, *shape)
    maps /= maps.abs().square().sum((0, 1)).sqrt()
    psf = torch.polar(torch.ones(wide), 6 * torch.rand(wide, generator=g))
    if regular:
        mask = torch.zeros(wide)
        mask[..., ::2, :] = 1
    else:
        mask = (torch.rand(*wide[:-1], 1, generator=g) < 0.4).float().expand(wide).contiguous()
    given = maps if sets else maps[0]
    A = mr.Wave(given.to(DEVICE), over, psf.to(DEVICE), mask=mask.to(DEVICE), sets=bool(sets), centred=centred)
    x, y = cplx(*A.ishape).to(DEVICE), cplx(*A.oshape).to(DEVICE)
    M, P, W = (t.to(DEVICE) for t in (maps, psf, mask))
    lo, phase = over // 2 - shape[-1] // 2, tuple(range(1, len(shape)))

    def fft(v, axes, back=False):
        v = torch.fft.ifftshift(v, dim=axes) if centred else v
        v = (torch.fft.ifftn if back else torch.fft.fftn)(v, dim=axes, norm="ortho")
        return torch.fft.fftshift(v, dim=axes) if centred else v

    def there(v):
        v = v.cdouble().reshape(max(sets, 1), *shape)
        v = torch.nn.functional.pad(torch.einsum("sc...,s...->c...", M.cdouble(), v), (lo, over - shape[-1] - lo))
        return fft(fft(v, (-1,)) * P.cdouble(), phase) * W

    def back(v):
        v = fft(fft(v.cdouble() * W, phase, True) * P.cdouble().conj(), (-1,), True)[..., lo : lo + shape[-1]]
        return torch.einsum("sc...,c...->s...", M.cdouble().conj(), v).reshape(A.ishape)

    return A, x, y, there, back


if what == "small":
    for seed, shape in enumerate([(16, 16), (32, 24), (8, 16, 16), (16, 12, 32), (64, 64), (32, 32, 32)], 179):
        for coils, sets in ((4, 2), (3, 3), (8, 4), (4, 0)):
            for centred in (True, False):
                A, x, y, there, back = case(shape, shape[-1] * 3 // 2, coils, sets, centred, seed=seed)
                a, b, n = A(x), A.H(y), A.N(x)
                off = rel(a, there(x)), rel(b, back(y)), rel(n, back(there(x)))
                z = x.clone().requires_grad_()
                r = A(z) - y
                (r.real.square().sum() + r.imag.square().sum()).backward()
                off += (rel(z.grad, 2 * back(there(x) - y)),)
                flag = "ok" if max(off) < 5e-6 else "WRONG"
                print(
                    f"{flag} {shape} coils {coils} sets {sets} centred {centred}: A, A.H, A.N, gradient "
                    + " ".join(f"{v:.1e}" for v in off) + f", dot {dot(A, x, y, a, b):.1e}",
                    flush=True,
                )
    sys.exit()

n = (256, 256) if what == "2d" else (128, 128, 128)
cases = [(n, n[-1] * 3 // 2, 8, 2, {}), (n, n[-1] * 2, 8, 2, {}), (n, n[-1] * 2, 12, 4, {})]
cases += [(n, n[-1] * 2, 8, 2, {"centred": False}), (n, n[-1] * 2, 8, 2, {"regular": True}), (n, n[-1] * 2, 8, 0, {})]
for shape, over, coils, sets, more in cases:
    said = "x".join(map(str, shape)) + f" read {over} coils {coils} sets {sets}" + "".join(f" {k} {v}" for k, v in more.items())
    for budget in budgets:
        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            with mr.memory(budget=None if budget == "none" else budget):
                A, x, y, _, _ = case(shape, over, coils, sets, **more)
                a, b, c = A(x), A.H(y), A.N(x)
                near, off = dot(A, x, y, a, b), kept(keep, said, (a, b, c))
                rhs = A.H(a)
                del a, b, c
                ways = {"A": lambda: A(x), "A.H": lambda: A.H(y), "A.N": lambda: A.N(x)}
                ways["CG 20"] = lambda: mr.cg(A.N, rhs, lam=0.05, iters=20)
                image = kept(keep, said + " cg", (ways["CG 20"](),))
                text = [f"{k} {measured(f)}" for k, f in ways.items()]
                print(f"{said} | {budget} | " + " | ".join(text) + f" | off {off}, image {image}, dot {near:.1e}", flush=True)
                if budget == "none":
                    plans(A=A, AH=A.H, AN=A.N)
        except Exception as e:  # noqa: BLE001
            print(f"{said} | {budget} | {type(e).__name__}: {str(e)[:300]}", flush=True)
