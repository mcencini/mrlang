# Usage: run.sh CODE_FOLDER (only read), from anywhere; the scripts of bench and src/tests are CODE_FOLDER's
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 1
export PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 PYTHONPATH=$1/src:$1/bench:$1/src/tests:$HERE
O=$HOME/mrlang-a40/runs/ahead; mkdir -p "$O"; rm -f "$O"/*.txt; K=$HOME/mrlang-a40/tmp/ahead; mkdir -p "$K"; rm -f "$K"/*.pt
one() { flock ~/a40.lock timeout 600 python -u "$@" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $? $*" >> "$O/found.txt"; }
export MRLANG_LINES_LIBRARY=$HERE/lines_cuda.so
for N in 256 192; do for WAY in full tight there full tight there; do
  echo "# product $N $WAY" >> "$O/found.txt"
  MRLANG_AHEAD=$WAY one $1/bench/plane_in_cache/generated.py lines $N $N 8
done; done
for TURN in 1 2; do for WAY in shipped full tight there copied; do
  export MRLANG_AHEAD=$WAY MRLANG_TURNED=0 MRLANG_LINES_LIBRARY=$HERE/lines_cuda.so
  [ $WAY = copied ] && { unset MRLANG_TURNED; export MRLANG_AHEAD=full; }
  [ $WAY = shipped ] && unset MRLANG_LINES_LIBRARY
  echo "## solves $WAY" >> "$O/found.txt"
  for C in fista-wavelet-lines-256x256x256-c8 admm-tv-lines-192x192x192-c8 cg-lines-256x256x256-c8; do one timed.py time $C 0 "$K"; done
done; done
rm -f "$K"/*.pt; echo done > "$O/done.txt"
