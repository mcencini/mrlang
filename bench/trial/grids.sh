#!/bin/bash
# grids.sh: whole T1 fits at 192^3 with 8 images a coil on every grid
prlimit --core=1:1 --pid $$
. ~/mrlang-a40/env.sh
T=~/mrlang-a40/limits/grids; R=~/mrlang-a40/runs/few; cd $R
export PYTHONPATH=$T/src:$T/src/tests:$T/bench PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 SOLVER=voxelwise GRIDS=5,1,1
gpu() { flock ~/a40.lock timeout 1500 python -u "$@"; }
( cd $T/src && gpu -m pytest -q -p no:cacheprovider tests/test_joint.py -k "few_times or made_in_every_pass" 2>&1 | tail -15 ) > grids-tests.txt
B=$T/src/tests/bench_volume_t1.py; S=5x3+5x3+5x3+5x3+20x3
fit() { { echo "## $1"; rm -f scan/T1.pt; BETWEEN=$2 WAY=$3 INNER=$4 gpu $B $R/scan fit cuda $5
    python $B $R/scan compare; cp scan/T1.pt grids_$1.pt; } >> grids.txt 2>> grids-errors.txt; }
rm -f grids.txt grids-errors.txt
fit all 0 auto $S,8x3,1x4
fit gridded 3e-4 gridded $S,8x3,1x4
fit auto 3e-4 auto $S,8x3,1x4
fit auto_8G 3e-4 auto $S,8x3,1x4 8G
fit all_long 0 auto $S,20x3,5x3
fit auto_long 3e-4 auto $S,20x3,5x3
python - >> grids.txt 2>> grids-errors.txt <<'P'
import torch
from bench_nlinv import scene
tissue = scene(192, 1)[0]
for a, b in (("gridded", "all"), ("auto", "all"), ("auto_8G", "all"), ("auto_long", "all_long")):
    x, y = (torch.load(f"grids_{k}.pt") for k in (a, b))
    for part, T1 in zip(tissue, (0.4, 0.9, 1.6)):
        inside = -torch.nn.functional.max_pool3d(-part[None], 3, 1, 1)[0] > 0
        v = (100 * (x[inside] / y[inside] - 1)).sort().values
        q = [float(v[int(p * (len(v) - 1))]) for p in (0.05, 0.5, 0.95)]
        print(f"{a} against {b}, T1 {T1}: median {q[1]:+.3f} %, 5 to 95 % of voxels {q[0]:+.2f} to {q[2]:+.2f}")
P
echo finished >> grids.txt
