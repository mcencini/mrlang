"""Time of every kernel in the normal, encoding and adjoint of bench_motion.py's case.

    python -W ignore profile_motion.py bartorch|mrlang [coils] [kernels, or 0] [oblique]
"""

import collections
import sys

import torch
from bench_motion import SHAPE, VOXEL, poses, scene, shots
from torch.profiler import ProfilerActivity, profile

way, coils = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
size = int(sys.argv[3]) if len(sys.argv) > 3 else 0
played = poses(oblique="oblique" in sys.argv)
maps, x = (t.cuda() for t in scene(SHAPE, coils))
if way == "bartorch":
    from bartorch.tools._motion import ShotSense

    A = ShotSense(maps, shots(), VOXEL).posed(*played)
    normal = A.normal
else:
    import mrlang as mr

    more = {"kernels": size} if size else {}
    A = mr.ShotSense(maps, shots(), VOXEL, **more).posed(*played)
    normal = A.N
y = A(x)
REPEATS = 10
for name, f in (("normal", lambda: normal(x)), ("adjoint", lambda: A.H(y))):
    f(), f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        for _ in range(REPEATS):
            f()
        torch.cuda.synchronize()
    count, total = collections.Counter(), collections.Counter()
    for e in p.events():
        if str(e.device_type).endswith("CUDA"):
            kernel = e.name.replace("(anonymous namespace)::", "").split("(")[0][:70]
            count[kernel] += 1
            total[kernel] += e.time_range.elapsed_us()
    print(f"== {way} {name}: {sum(total.values()) / REPEATS / 1e3:.2f} ms on the card")
    for k, t in total.most_common(16):
        print(f"{t / REPEATS / 1e3:8.2f} ms {count[k] / REPEATS:7.1f} calls  {k}")
