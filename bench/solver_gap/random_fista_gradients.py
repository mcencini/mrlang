"""Gradients of random mr.fista solves with l1 against the exact ones of the same problem,
in double precision with the operator as a matrix.
python random_fista_gradients.py cpu|cuda SEED SECONDS   (PYTHONPATH=src:src/tests)"""
import random, statistics, sys, time
import torch, mrlang as mr
P, dev = mr.priors, sys.argv[1]
c, z = torch.complex64, torch.complex128
rel = lambda p, q: float((p - q).norm() / q.norm().clamp_min(1e-30))  # noqa: E731


def run(s):
    r, g = random.Random(s), torch.Generator().manual_seed(s)
    n = lambda *k: torch.randn(k, dtype=c, generator=g)  # noqa: E731
    sp = tuple(r.choice([4, 5, 6, 8, 9]) for _ in range(r.choice([2, 2, 3])))
    lead = r.choice([(), (), (2,), (3,)]) if len(sp) == 2 else ()
    maps = n(6, *sp)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = (torch.rand((*lead, *sp[:-1], 1), generator=g) < r.choice([0.6, 0.8, 1.0])).float()
    if lead:
        maps = maps[:, None].expand(6, lead[0], *sp)
    A = mr.Sense(maps.to(dev), mask=mask.to(dev))
    shape = A.ishape
    count = torch.Size(shape).numel()
    N = torch.stack([A.N(e.reshape(shape).to(dev)).cpu().flatten()
                     for e in torch.eye(count, dtype=c)], 1).to(z)
    N = (N + N.mH) / 2
    top = float(torch.linalg.eigvalsh(N)[-1])
    N = N + 0.05 * top * torch.eye(count)  # one solution, found in few steps
    lam = 0.05 * top
    x = n(*shape) * (torch.rand(shape, generator=g) < 0.5)
    b = (N @ x.flatten().to(z)).reshape(shape).to(c) + 0.02 * n(*shape)
    joint = tuple(sorted(r.sample(range(len(shape)), r.choice([0, 0, 1, 1, 2]))))
    if len(joint) == len(shape):
        joint = joint[:-1]
    where = None
    if r.random() < 0.3:
        where = torch.rand([1 if a in joint else m for a, m in enumerate(shape)], generator=g)
    w = top * r.choice([0.02, 0.1, 0.3])
    step, learn = 0.95 / (1.05 * top), r.random() < 0.3
    size = torch.tensor(w, requires_grad=True) if learn else w
    prior = P.L1(size, joint, **({} if where is None else {"where": where}))
    given = b.clone().to(dev).requires_grad_()
    normal = A.N + lam * mr.Identity(shape) if hasattr(mr, "Identity") else None
    iters = r.choice([300, 301])
    how = dict(step=step, iters=iters)
    if r.random() < 0.3:
        how["pqr"] = "optimized"
    y = mr.fista(normal, given, prior, **how)
    y.abs().square().sum().backward()

    bz, wz = b.to(z).requires_grad_(), torch.tensor(float(w), dtype=torch.float64, requires_grad=True)
    own = 1.0 if where is None else where.double()

    def prox(v):
        m = v.abs().square().sum(joint, keepdim=True) if joint else v.abs().square()
        m = m.clamp_min(1e-300).sqrt()
        return v * (1 - wz * own * step / m).clamp_min(0)

    one = lambda v: prox(v - step * ((N @ v.flatten()).reshape(shape) - bz))  # noqa: E731
    u = torch.zeros(shape, dtype=z)
    with torch.no_grad():
        for _ in range(1500):
            u = one(u)
    u.requires_grad_()
    out = one(u)
    v = seed = 2 * out.detach()
    for _ in range(1500):
        v = seed + torch.autograd.grad(out, u, v, retain_graph=True)[0]
    gb, gw = torch.autograd.grad(out, (bz, wz), v)
    far = [rel(y.detach().cpu(), out.detach()), rel(given.grad.cpu(), gb)]
    zeros = float((out == 0).double().mean())
    if learn:
        far.append(abs(float(size.grad) - float(gw)) / max(abs(float(gw)), 1e-30))
    return far, (shape, joint, where is not None, learn, how.get("pqr", ""), round(zeros, 2))


s, end = int(sys.argv[2]), time.time() + float(sys.argv[3])
run(s)
got = []
while time.time() < end:
    try:
        got.append((*run(s), s))
    except Exception as e:  # noqa: BLE001
        print("ERR", s, type(e).__name__, str(e)[:200])
    s += 1
got = [t for t in got if t[1][-1] < 1]
print(mr.__file__, len(got), "solves with some of the image left")
for k, name in enumerate(["image", "gradient of the data", "gradient of the weight"]):
    each = sorted(((t[0][k], t[2], t[1]) for t in got if len(t[0]) > k), key=lambda t: -t[0])
    print(name, len(each), "median %.1e" % statistics.median(t[0] for t in each),
          "above 1e-3:", sum(t[0] > 1e-3 for t in each))
    for t in each[:3]:
        print("   %.1e" % t[0], *t[1:])
