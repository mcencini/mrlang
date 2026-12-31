"""CG of paper/mrm/whole.py after 30 steps: PyTorch's loop against mr.cg,
with cost and residual by PyTorch's own operator, sums in double precision."""
import json, sys, pathlib
import torch
import whole

out = pathlib.Path(sys.argv[1]); tag = sys.argv[2]
D = torch.complex128


def dot(a, b):
    return complex(sum(torch.vdot(u.flatten().to(D), v.flatten().to(D)) for u, v in zip(a, b)))


def norm(a):
    return dot(a, a).real ** 0.5


with torch.no_grad():
    p = whole.inputs("cg", "cuda")
    N, b = whole.eager(p), p["rhs"]
    inside = p["x"].abs() > 0
    images = {}
    for iters in (30,):
        whole.ITERS["cg"] = iters
        for stage in ("pytorch", "whole"):
            x = whole.solver("cg", stage, p)().clone()
            Nx = N(x)
            row = {
                "places": tag, "iterations": iters, "stage": stage,
                "cost": 0.5 * dot(x, Nx).real - dot(b, x).real,
                "residual": norm(b - Nx) / norm(b),
                "from_truth": float((x - p["x"])[inside].norm() / p["x"].norm()),
            }
            images[stage] = x
            if iters == 30:
                torch.save(x.cpu(), out / f"cg.{stage}.places-{tag}.30.pt")
            if stage == "whole":
                ref = images["pytorch"]
                row["from_pytorch"] = norm(x - ref) / norm(ref)
            print(json.dumps(row), flush=True)
            with open(out / "iterations.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            del Nx
