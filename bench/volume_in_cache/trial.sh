# A40: y and x of a volume in the cache, and today's passes.  Usage: trial.sh CODE_FOLDER
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; cd "$1/src" || exit 1
O=$HOME/mrlang-a40/runs/volume-in-cache; mkdir -p "$O"
flock ~/a40.lock timeout 900 python -u "$HERE/volume.py" "$HERE/volume.so" > "$O/volume.txt" 2> "$O/volume.err"; echo "exit $?" >> "$O/volume.txt"
for CASE in "192 lines --rank 4 --coils 1" "256 lines --rank 4 --coils 1" "192 lines --coils 1" "256 lines --coils 1"; do
  flock ~/a40.lock timeout 600 python -u "$HERE/by_pass.py" $CASE >> "$O/today.txt" 2>> "$O/today.err"; echo "exit $? $CASE" >> "$O/today.txt"
done
echo done > "$O/done.txt"
