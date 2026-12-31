"""FISTA with low rank on spokes: PyTorch's operator and the compiled one at the default
accuracy of the transform and at tighter ones; the right side and step stay the same."""
import json, pathlib, sys
import torch
import mrlang as mr
import whole
from ablation import eager

out = pathlib.Path(sys.argv[1])
far = lambda a, b: float((a - b).norm() / b.norm())
with torch.no_grad():
    p = whole.inputs("lowrank", "cuda")
    prox = lambda v, s: whole.lowrank_prox(v, whole.WEIGHT["lowrank"] * s)
    b, kept, products = p["rhs"], {}, {}
    for eps, up in ((1e-3, 1.25), (1e-5, 2.0), (1e-6, 2.0)):
        A = mr.Sense(p["maps"], traj=p["traj"], basis=p["basis"].real.contiguous(), tolerance=eps, upsampling=up)
        for name, N in (("pytorch", eager(p, eps=eps, upsampling=up)), ("encoding", A.N)):
            key = f"{name} {eps:g}"
            try:
                products[key] = N(p["x"]).clone()
                kept[key] = whole.fista(N, b, prox, p["step"], 30).clone()
            except Exception as e:
                print(key, "failed:", str(e)[:200]); continue
    rows = []
    for a in kept:
        for c in kept:
            if a < c:
                rows.append({"a": a, "b": c, "image": far(kept[a], kept[c]), "one_product": far(products[a], products[c])})
                print(json.dumps(rows[-1]), flush=True)
(out / "lowrank.accuracy.json").write_text(json.dumps(rows, indent=1) + "\n")
