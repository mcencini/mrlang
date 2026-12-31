"""Do two encodings of the same tensors differ by more than two calls of one?
python made_anew.py DEV.JSON ENCODINGS CALLS"""
import json, os, pathlib, sys
import torch
import mrlang as mr
from bench import schedule_v2
from in_double import Doubled

M, CALLS = int(sys.argv[2]), int(sys.argv[3])
manifest, given, sense, RAW = json.load(open(sys.argv[1])), {}, mr.Sense, {}


def kept(maps, **k):
    given.update(maps=maps, **k)
    given["A"] = sense(maps, **k)
    return given["A"]


mr.Sense = kept
torch.set_grad_enabled(False)
off = lambda a, b: float((a - b).norm()) / float(b.norm())
tell = lambda v: "median %.2e  min %.2e  max %.2e" % (sorted(v)[len(v) // 2], min(v), max(v))
for name in ("c10-54", "c00-55", "c10-55"):
    a = schedule_v2.make(manifest, name, lambda v: v.to("cuda"))
    x, maps, traj, AH = a["x"], given["maps"], given["traj"], name.endswith("54")
    n = maps.shape[-1]
    points = next(f for f in given["A"]._factors() if hasattr(f, "_points"))._points
    ref = Doubled(maps, traj, (n,) * 3, points, 5)
    D = ref.adjoint(x) if AH else ref(x)
    del ref, a, points
    given.clear()
    within, to_double, means, each = [], [], [], []
    for e in range(M):  # the same tensors, an encoding made anew
        A = sense(maps, traj=traj)
        op = A.H if AH else A.N
        calls = [op(x).clone() for _ in range(CALLS)]
        mean = sum(v.to(torch.complex128) for v in calls) / CALLS
        within += [off(v, mean) for v in calls]
        to_double += [off(v, D) for v in calls]
        means.append(mean.cpu()), each.append(calls[0].cpu())
        del A, op, calls, mean
    between = [off(means[i], means[j]) for i in range(M) for j in range(i)]
    all_ = sum(means) / M
    others = [off(each[i], (all_ * M - means[i]) / (M - 1)) for i in range(M)]
    D = D.cpu()
    RAW[name] = dict(calls_to_mean_of_their_encoding=within, means_of_two_encodings=between, one_call_to_double=to_double,
                     mean_of_an_encoding_to_double=[off(m, D) for m in means], one_call_to_mean_of_the_other_encodings=others,
                     mean_of_all_encodings_to_double=[off(all_, D)])
    print(f"\n{name}: {M} encodings of the same tensors, {CALLS} calls each")
    for k, v in RAW[name].items():
        print(f"  {k.replace('_', ' '):46s} {tell(v)}  above 2e-6: {sum(q > 2e-6 for q in v)} of {len(v)}", flush=True)
pathlib.Path(os.environ["TMPDIR"], "encodings-raw.json").write_text(json.dumps(RAW, indent=1))
