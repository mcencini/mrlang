# The transforms of a gridded product, cuFFT with callbacks against line kernels.  Usage: run.sh CODE_FOLDER
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; O=$HOME/mrlang-a40/runs/gridded-lines; mkdir -p "$O"; rm -f "$O"/*.txt; cd "$1/src" || exit 1
for N in 256 192; do
  flock ~/a40.lock timeout 600 python -u "$HERE/fine.py" "$1" "$HERE/fine.so" $N >> "$O/times.txt" 2>> "$O/errors.txt" || echo "exit $? $N" >> "$O/times.txt"
done
echo done > "$O/done.txt"
