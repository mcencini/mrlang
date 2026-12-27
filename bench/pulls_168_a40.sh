#!/bin/bash
# Pull requests 168 (odd lengths), 169 (volumes of one plane) and 170 (2-D coil kernels
# off the grid) on the A40, each alone against round sixteen, a part a job of the queue:
#   pulls_168_a40.sh odd-tests|odd-135|odd-255|plane|kernels NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
with() { # the code's folder, then what to run
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$new/bench \
    flock ~/a40.lock timeout 600 python -u "$@" 2>&1 | tail -n 120
}
suite() { with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$@"; }

cat >"$here/applied.py" <<'P'
"""A, its adjoint and its normal operator: time, peaks, error, and how they run."""
import statistics, sys, time
import mrlang as mr, torch
from card_memory import peak

def cplx(g, *s):
    return torch.randn(*s, dtype=torch.complex64, generator=g)

def row(name, op, x, want):
    try:
        y = op(x)
    except Exception as e:  # what the code before says
        print(f"{name:34s} {type(e).__name__}: {str(e)[:120]}")
        return
    most, times = peak(lambda: op(x)), []
    for _ in range(30):
        torch.cuda.synchronize()
        begun = time.perf_counter()
        op(x)
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - begun))
    off = float((y.cpu() - want).norm() / want.norm())
    print(f"{name:34s} {statistics.median(times):8.3f} ms (least {min(times):.3f}),"
          f" tensors {most[0]:.1f} MiB, driver {most[1]:.1f} MiB, off {off:.1e}")
    return op

what = sys.argv[1]
for shape, coils in {
    "plane": [((1, 10, 10), 3), ((1, 7, 6), 3), ((1, 8, 10), 3), ((1, 256, 256), 8),
              ((1, 255, 255), 8), ((1, 384, 384), 16)],
    "kernels": [((64, 64), 8), ((256, 256), 8), ((320, 320), 16)],
}[what]:
    for rank in (None,) if what == "plane" else (None, 4):
        g = torch.Generator().manual_seed(151)
        lead = () if rank is None else (rank,)
        x = cplx(g, *lead, *shape)
        how = {}
        if what == "plane":
            maps = cplx(g, coils, *shape)
            how["mask"] = (torch.rand(shape, generator=g) < 0.4).float()
        else:
            maps = cplx(g, coils, 12, 12)
            frames, read = (1 if rank is None else 8), 2 * shape[-1]
            turn = 6.3 * torch.rand(frames, 32, 1, generator=g)
            along = (torch.arange(read) + 0.5) / read - 0.5
            way = torch.stack([turn.cos(), turn.sin()], -1)
            traj = along[:, None] * way * (shape[0] - 0.1)
            how["traj"] = traj if rank else traj[0]
            if rank:
                how["basis"] = torch.linalg.qr(torch.randn(frames, rank, generator=g))[0].T.contiguous()
            how["kernels"] = True
        def made(device):
            to = {k: v.to(device) if torch.is_tensor(v) else v for k, v in how.items()}
            image = {"image_shape": x.shape} if what == "kernels" else {}
            return mr.Sense(maps.to(device), **image, **to)
        A, B = made("cpu"), made("cuda")
        k, n = A(x), A.N(x)
        for budget in (None, "4MiB"):
            with mr.memory(budget=budget):
                name = "x".join(map(str, x.shape)) + f" c{coils} {budget or 'free'}"
                row(name + " A", B, x.cuda(), k)
                row(name + " A.H", B.H, k.cuda(), A.H(k))
                row(name + " A.N", B.N, x.cuda(), n)
                if what == "plane":
                    for part, op in (("A", B), ("A.H", B.H), ("A.N", B.N)):
                        print("   ", part, " / ".join(op.plan("cuda").strip().splitlines())[:300])
P

case $1 in
odd-tests) suite "$new"/src/tests/test_odd_callback_plans.py "$new"/src/tests/test_native_solvers.py ;;
odd-135 | odd-255)
  n=${1#odd-}
  with "$old" "$new/bench/odd_solves.py" --only "$n" --budgets none,512MiB
  for way in default plain callbacks; do
    with "$new" "$new/bench/odd_solves.py" --way $way --only "$n" --budgets none,512MiB
  done
  ;;
plane)
  suite "$new"/src/tests/test_singleton_map_shapes.py "$new"/src/tests/test_whole_kernels.py
  for code in "$old" "$new"; do with "$code" applied.py plane; done
  ;;
kernels)
  suite "$new"/src/tests/test_gridded_admission.py "$new"/src/tests/test_igrog.py
  for code in "$old" "$new"; do with "$code" applied.py kernels; done
  for code in "$old" "$new"; do
    python -u "$new/bench/round.py" run --lock ~/a40.lock --only radial --turns 1 \
      --src "$code/src" --out "$here/$(basename "$code").jsonl" 2>&1 | tail -n 20
  done
  ;;
esac
