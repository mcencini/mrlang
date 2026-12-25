# Flat planes in the cache with three trial libraries.  Usage: run.sh CODE_FOLDER
# (tile, straight and known.so unpacked beside this file)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; cd "$1/src" || exit 1
O=$HOME/mrlang-a40/runs/planes-straight; mkdir -p "$O"; rm -f "$O"/*.txt
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,memory.used --format=csv -l 5 > "$O/clocks.csv" & W=$!
while read -r CASE; do
  for LIB in tile straight known known straight tile; do
    printf '%-9s' $LIB >> "$O/times.txt"
    MRLANG_WISDOM=0 MRLANG_LINES=1 MRLANG_LINES_LIBRARY=$HERE/$LIB.so flock ~/a40.lock timeout 300 \
      python -u ../bench/plane_in_cache/generated.py $CASE >> "$O/times.txt" 2>> "$O/errors.txt" || echo "exit $? $CASE" >> "$O/times.txt"
  done
done <<'C'
slices 256 128 8
slices 192 192 8
slices 256 256 8
slices 256 256 32
slices 128 320 8
slices 96 384 8
slices 192 160 8
slices 256 240 8
slices 64 512 8
filled 128 192 8
filled 128 128 8
cine 64 256 8
subspace 32 128 8
C
kill $W; echo done > "$O/done.txt"
