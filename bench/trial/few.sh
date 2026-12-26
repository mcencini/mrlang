#!/bin/bash
# few.sh: whole T1 fits at 192^3 with and without interpolation between a few times
prlimit --core=1:1 --pid $$
. ~/mrlang-a40/env.sh
T=~/mrlang-a40/limits/few; R=~/mrlang-a40/runs/few; mkdir -p $R; cd $R
export PYTHONPATH=$T/src:$T/src/tests:$T/bench PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
gpu() { flock ~/a40.lock timeout 1500 python -u "$@"; }
( cd $T/src && gpu -m pytest -q -p no:cacheprovider tests/test_joint.py -k "few_times or made_in_every_pass" 2>&1 | tail -15 ) > tests.txt
B=$T/src/tests/bench_volume_t1.py
python $B $R/scan data 192
fit() { # name, BETWEEN, WAY, GRIDS, INNER, budget
  { echo "## $1"; BETWEEN=$2 WAY=$3 GRIDS=$4 INNER=$5 SOLVER=voxelwise gpu $B $R/scan fit cuda $6
    python $B $R/scan compare; cp $R/scan/T1.pt $R/T1_$1.pt; } >> fits.txt 2>> errors.txt; }
S=5x3+5x3+5x3+5x3+20x3
fit all 0 auto 5,1,1 $S,8x3,1x4
fit few 1e-3 gridded 5,1,1 $S,8x3,1x4
fit few_auto 1e-3 auto 5,1,1 $S,8x3,1x4
fit few_auto_8G 1e-3 auto 5,1,1 $S,8x3,1x4 8G
fit fewer_off 3e-4 gridded 5,1,1 $S,8x3,1x4
fit all_long 0 auto 5,1,1 $S,20x3,5x3
fit few_long 1e-3 gridded 5,1,1 $S,20x3,5x3
for how in "0 auto" "1e-3 gridded" "1e-3 auto"; do set -- $how
  { echo "## product $how"; BETWEEN=$1 WAY=$2 gpu $B $R/scan steps cuda; } >> products.txt 2>> errors.txt; done
python - >> fits.txt 2>> errors.txt <<'P'
import torch
from bench_nlinv import scene
tissue = scene(192, 1)[0]
m = {k: torch.load(f"T1_{k}.pt") for k in ("all", "few", "few_auto", "few_auto_8G", "fewer_off", "all_long", "few_long")}
for a, b in (("few", "all"), ("few_auto", "all"), ("few_auto_8G", "all"), ("fewer_off", "all"), ("few_long", "all_long"), ("all_long", "all")):
    for part, T1 in zip(tissue, (0.4, 0.9, 1.6)):
        inside = -torch.nn.functional.max_pool3d(-part[None], 3, 1, 1)[0] > 0
        v = 100 * (m[a][inside] / m[b][inside] - 1)
        q = v.quantile(torch.tensor([0.05, 0.5, 0.95])).tolist() if v.numel() < 1.6e7 else v[::4].quantile(torch.tensor([0.05, 0.5, 0.95])).tolist()
        print(f"{a} against {b}, T1 {T1}: median {q[1]:+.3f} %, 5 to 95 % of voxels {q[0]:+.2f} to {q[2]:+.2f}")
P
echo finished >> fits.txt
