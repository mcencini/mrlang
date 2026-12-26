# Usage: taken_after_a40.sh BEFORE AFTER, folders with src/mrlang (only read); from the folder that holds bench/
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=
O=$HOME/mrlang-a40/runs/taken-after; mkdir -p "$O"; rm -f "$O"/*; K=$HOME/mrlang-a40/tmp/taken-after; mkdir -p "$K"; rm -f "$K"/*.pt
for TURN in 1 2; do for SRC in "$1" "$2"; do
  echo "## $SRC" >> "$O/found.txt"
  for C in "cg-radial-256x256x256-c6-r4-k24 8" "cg-radial-256x256x256-c6-r4-k24 0" "cg-radial-192x192x192-c6-r4-k24-in1G 0" "cg-radial-192x192x192-c6-r4-k24-in1G 4"; do
    PYTHONPATH=$SRC/src:$HERE/bench:$HERE/src/tests flock ~/a40.lock timeout 900 python -u bench/taken_why.py time $C "$K" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $? $C" >> "$O/found.txt"
  done
done; done
rm -f "$K"/*.pt
cd "$2/src" && PYTHONPATH=$2/src flock ~/a40.lock timeout 1700 python -u -m pytest -p no:cacheprovider -q tests/test_coils.py tests/test_frontend.py -k "cuda and (toeplitz or basis or radial or stream or set or slab) or test_coils" >> "$O/tests.txt" 2>&1
echo done > "$O/done.txt"
