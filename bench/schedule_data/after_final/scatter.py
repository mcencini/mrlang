"""Scatter of repeated calls of case 55 (N, gridding in a volume) on the same input.
python scatter.py DEV.JSON CALLS"""
import json, os, pathlib, sys, time
import torch
import mrlang as mr
from bench import schedule_v2
from in_double import Doubled

LIMIT, CALLS, WIDTH = 2e-6, int(sys.argv[2]), 5
DOUBLE_ONLY = [int(v) for v in sys.argv[3:]]
manifest = json.load(open(sys.argv[1]))
base = next(r for r in manifest["cases"] if r["id"] == "c00-55")
rows = [next(r for r in manifest["cases"] if r["id"] == i) for i in ("c00-55", "c10-55")]
rows += [dict(base, id=f"extra-{n}", size=n, coils=3) for n in (152, 184)]
if DOUBLE_ONLY:
    rows = [dict(base, id=f"extra-{n}", size=n, coils=3) for n in DOUBLE_ONLY]
for r in rows:  # a size the development set has not draws as 192 does
    for k, v in list(manifest["streams"].items()):
        if k.startswith("192/"):
            manifest["streams"].setdefault(f"{r['size']}/" + k[4:], v)
assert not {r["size"] for r in rows} & {104, 112, 208, 232}
given, sense = {}, mr.Sense


def kept(maps, **k):
    given.update(maps=maps, **k)
    given["A"] = sense(maps, **k)
    return given["A"]


mr.Sense = kept
torch.set_grad_enabled(False)


def off(a, b):
    return float((a - b).norm()) / float(b.norm())


RAW = {}  # case: {what: every distance}


def line(name, v):
    RAW.setdefault(row["id"], dict(size=row["size"], coils=row["coils"], distances={}))["distances"][name] = v
    q = sorted(v)
    at = lambda p: q[min(len(q) - 1, round(p * (len(q) - 1)))]
    print(f"  {name:42s} min {q[0]:.3e}  median {at(.5):.3e}  95% {at(.95):.3e}  max {q[-1]:.3e}"
          f"  above 2e-6: {sum(e > LIMIT for e in q)} of {len(q)}, bit for bit equal: {sum(e == 0 for e in q)}", flush=True)


def calls(name, op, x, where=False):
    first = op(x).clone()
    last, to_first, to_last, pair = first, [], [], None
    total, square = first.to(torch.complex128), first.to(torch.complex128).abs().square().sum()
    for _ in range(CALLS - 1):
        y = op(x).clone()
        to_first.append(off(y, first)); to_last.append(off(y, last))
        if pair is None and to_first[-1]:
            pair = y - first
        total += y; square += y.to(torch.complex128).abs().square().sum()
        last = y
    line(name + ", to the first", to_first)
    line(name + ", to the one before", to_last)
    mean = total / CALLS
    m = float(mean.abs().square().sum())
    RAW[row["id"]].setdefault("rms_to_mean", {})[name] = (max(0., float(square) / CALLS - m) / m) ** .5
    print(f"  {name}: rms distance of a call to the mean of all {(max(0., float(square) / CALLS - m) / m) ** .5:.3e},"
          f" first call to the mean {float((first - mean).norm()) / m ** .5:.3e}")
    if where and pair is not None:
        n = pair.shape[-1]
        k = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(pair.to(torch.complex128)), norm="ortho"))
        e, c = k.abs().square(), n // 2
        whole = float(e.sum())
        for w in (4, 8, 16, 32):
            s = slice(c - w // 2, c + w // 2)
            print(f"  pair: central {w}^3 of k-space holds {float(e[s, s, s].sum()) / whole:.4f} of the energy of the difference"
                  f" ({(w / n) ** 3:.1e} of the volume)")
        for what, t in (("image", pair.abs()), ("k-space, centre at n/2", k.abs())):
            at = int(t.argmax()); place = [at // n // n, at // n % n, at % n]
            print(f"  pair: largest value in the {what}: {float(t.max()):.3e} at {place}")
        print(f"  pair: relative distance {float(pair.norm()) / float(first.norm()):.3e}, largest / rms in the image {float(pair.abs().max() / pair.abs().square().mean().sqrt()):.1f}")


def one_coil(T, s, by):
    """Where two equal calls of the bare NUFFT^H differ: coil 0, no maps, the division
    by the kernel's transform undone, so what is left lies as it does on the fine grid."""
    first = T(s)[0].clone()
    pair = T(s)[0] - first
    v = pair.to(torch.complex128) / by.abs()
    k = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(v), norm="ortho")).abs().square()
    n, whole = k.shape[-1], float(k.sum())
    c = n // 2
    print(f"  NUFFT^H of coil 0 without maps, two calls: {off(first + pair, first):.3e} apart")
    if not whole:
        return
    for w in (2, 4, 8, 16, 32):
        z = slice(c - w // 2, c + w // 2)
        print(f"    kernel undone: central {w}^3 of k-space holds {float(k[z, z, z].sum()) / whole:.4f} of the energy ({(w / n) ** 3:.1e} of the volume)")
    at = int(k.argmax())
    print(f"    kernel undone: largest value in k-space (centre {c}) at {[at // n // n, at // n % n, at % n]}, {float(k.max()) / whole:.4f} of the energy")


def plan(op):
    try:
        return str(op.plan(torch.device("cuda", 0)))
    except Exception as e:
        return f"plan not told: {type(e).__name__}"


for row in rows:
    t = time.time()
    m = dict(manifest, cases=[row])
    a = schedule_v2.make(m, row["id"], lambda v: v.to("cuda"))
    A, op, x = given["A"], a["op"], a["x"]
    print(f"\n{row['id']}: size {row['size']}, {row['coils']} coils, {tuple(given['traj'].shape[:-1])} samples", flush=True)
    y = op(x); del y
    print("  way taken:", plan(op).strip().replace("\n", "\n    ")[:900])
    t0 = time.time()
    points = next(f for f in A._factors() if hasattr(f, "_points"))._points
    vol = (row["size"],) * 3
    D = {}
    for w in ((4, 5) if DOUBLE_ONLY else (WIDTH,)):
        made = Doubled(given["maps"], given["traj"], vol, points, w)
        by, D[w] = made.by, made(x)
        del made
        if DOUBLE_ONLY:
            print(f"  kernel of {w} points, in double precision: one ordinary call is {off(op(x), D[w]):.3e} away")
    D = D[WIDTH]
    print(f"  reference in double precision made in {time.time() - t0:.0f} s")
    hands = [a["by_hand"](x).clone() for _ in range(16)]
    mean = sum(v.to(torch.complex128) for v in hands) / 16
    line("16 by hand, to the 1st by hand", [off(v, hands[0]) for v in hands[1:]])
    line("16 by hand, to their mean", [off(v, mean) for v in hands])
    line("16 by hand, to double precision", [off(v, D) for v in hands])
    RAW[row["id"]]["mean_of_16_to_double"] = off(mean, D)
    print(f"  mean of the 16 by hand to double precision {off(mean, D):.3e}")
    far = {"one call by hand": [], "the mean of 16 by hand": [], "double precision": []}
    for _ in range(CALLS):
        y = op(x)
        for q, want in zip(far.values(), (hands[0], mean, D)):
            q.append(off(y, want))
    for what, q in far.items():
        line(f"ordinary call to {what}", q)
    del hands, mean, D, y
    calls("N, the ordinary call", op, x, True)
    s = A(x).clone()
    calls("NUFFT alone (A)", A, x)
    H = A.H
    calls("NUFFT^H alone (A.H), fixed samples", H, s)
    one_coil(next(f for f in A._factors() if hasattr(f, "_points")).H, s, by)
    if row["id"].startswith("extra"):
        C = sense(given["maps"], traj=given["traj"], toeplitz=True).N
        c = C(x)
        print("  convolution (toeplitz=True):", plan(C).strip().replace("\n", "\n    ")[:900])
        print(f"  convolution against gridding {off(c, op(x)):.3e} (their approximations differ)"); del c
        calls("N by convolution", C, x, True)
        del C
    print(f"  {time.time() - t:.0f} s")
    del A, op, x, H, s, a; given.clear(); torch.cuda.empty_cache()
    pathlib.Path(os.environ["TMPDIR"], "scatter-raw.json").write_text(json.dumps(dict(calls=CALLS, limit=LIMIT, unit="relative 2-norm", cases=RAW), indent=1))
