# Usage: cg.sh EARLIER LATER (code folders, only read): why CG on lines at 256^3 got slower
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 1
export PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0
O=$HOME/mrlang-a40/runs/ahead-cg; mkdir -p "$O"; rm -f "$O"/*.txt; K=$HOME/mrlang-a40/tmp/ahead-cg; mkdir -p "$K"; rm -f "$K"/*.pt
one() { # code, words
  echo "## $2 $3" >> "$O/found.txt"
  PYTHONPATH=$1/src:$1/bench:$1/src/tests:$HERE flock ~/a40.lock timeout 600 python -u timed.py time $3 0 "$K" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $?" >> "$O/found.txt"
}
for TURN in 1 2 3; do for C in cg-lines-256x256x256-c8; do
  one "$1" earlier $C
  one "$2" later $C
  MRLANG_PLANES_NO_ROOM=1 one "$2" later-maps-read-twice $C
  MRLANG_PLANES=0 one "$1" earlier-passes $C
  MRLANG_PLANES=0 one "$2" later-passes $C
done; done
rm -f "$K"/*.pt; echo done > "$O/done.txt"
