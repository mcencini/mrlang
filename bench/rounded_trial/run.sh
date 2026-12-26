# Usage: run.sh CODE_FOLDER (20a21f2b, only read)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE" || exit 1
rm -rf "$HERE/code"; mkdir -p "$HERE/code"; cp -rs "$1/src/mrlang" "$HERE/code/mrlang"
for F in "$HERE"/changed/*.py; do cp --remove-destination "$F" "$HERE/code/mrlang/"; done
export PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/code:$1/bench:$1/src/tests:$HERE
export MRLANG_LINES_LIBRARY=$HERE/lines_cuda.so
O=$HOME/mrlang-a40/runs/rounded; mkdir -p "$O"; rm -f "$O"/*.txt
one() { echo "## MRLANG_TURNED=$MRLANG_TURNED $*" >> "$O/found.txt"; flock ~/a40.lock timeout 600 python -u check.py "$@" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $?" >> "$O/found.txt"; }
export MRLANG_TURNED=0
for N in 256 192; do one product $N 8; one product $N 8; done
for T in 0 1; do
  export MRLANG_TURNED=$T
  one fista 256 8; one admm 192 8
done
echo done > "$O/done.txt"
