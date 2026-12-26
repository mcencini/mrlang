# Which arrays each case takes from the card twice.  Usage: run.sh CODE_FOLDER (only read)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src:$HERE/bench:$HERE/src/tests PYTHONDONTWRITEBYTECODE=1; cd "$HERE" || exit 1
O=$HOME/mrlang-a40/runs/taken-twice; mkdir -p "$O"; rm -f "$O"/*.txt
run() { echo "## $*" >> "$O/found.txt"; flock ~/a40.lock timeout 900 python -u bench/taken_twice.py "$@" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $? $*" >> "$O/found.txt"; }
for C in $(python -c "
from cases import CASES
from taken_twice import extra
print(*CASES, *extra())"); do run "$C"; done
for C in train-unet-lines-160x160x160-c6-r4 cg-radial-256x256x256-c6-r4-k24 fista-llr-lines-256x256x256-c8-r4-k24; do run "$C" --left 8; done
echo done > "$O/done.txt"
