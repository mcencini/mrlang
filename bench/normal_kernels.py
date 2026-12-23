# ruff: noqa: B023, E402, E501, F821, UP038
"""Which kernels the 3-D rank 4 normal runs at the Deli-CS size, their time and
memory, for 6 and 2 coils.  From src: python ../bench/normal_kernels.py [card]
("card": on a card filled until 8 GB are free)."""
import pathlib
import sys
import time

small = "card" in sys.argv
sys.argv = ["x", "cuda", "case=delics"]
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
import bench_tolerance as B
import mrlang as mr
import torch
from card_memory import peak

if small:
    left = torch.cuda.mem_get_info()[0] - 8 * 2**30
    ballast = torch.empty(left, dtype=torch.uint8, device="cuda")
maps, traj, basis, weights, x = B.problem()
maps, traj, basis, weights = (
    a.cuda().contiguous() for a in (maps, traj, basis, weights)
)
x = x.cuda()
for coils in (6, 2):
    for how in (True, "lines", "pairs"):
        try:
            A = mr.Sense(
                maps[:coils], traj=traj, basis=basis, weights=weights, toeplitz=how
            )
            N = A.N
            before = torch.cuda.memory_allocated()
            N(x)
            N(x)
            kept = (torch.cuda.memory_allocated() - before) / 2**20
            best = 1e9
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                y = N(x)
                torch.cuda.synchronize()
                best = min(best, time.perf_counter() - t)
                del y
            p = peak(lambda: N(x))
            print(
                f"### {coils} coils, toeplitz={how}: {1e3*best:.1f} ms, kept {kept:.0f}, added {p[1]:.0f} MiB",
                flush=True,
            )
            print(N.plan("cuda"), flush=True)
        except Exception as e:
            print(
                f"### {coils} coils, toeplitz={how}: {type(e).__name__}: {str(e)[:300]}",
                flush=True,
            )
        A = N = None
        torch.cuda.empty_cache()
