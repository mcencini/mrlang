# Factors 11 and 13 in the kernel for short ones (light) or not (three, of the folder beside).  Usage: run.sh CODE_FOLDER
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; cd "$1/src" || exit 1
O=$HOME/mrlang-a40/runs/planes-light; [ -f "$HERE/three.so" ] || cp "$HERE/../three/three.so" "$HERE/"; mkdir -p "$O"; rm -f "$O"/*.txt
while read -r CASE; do
  for N in three light; do
    for PLANES in 1 0; do
      printf '%-6s planes=%s ' $N $PLANES >> "$O/times.txt"
      env MRLANG_WISDOM=0 MRLANG_LINES=1 MRLANG_LINES_LIBRARY=$HERE/$N.so $( [ $PLANES = 0 ] && echo MRLANG_PLANES=0 ) flock ~/a40.lock timeout 300 \
        python -u ../bench/plane_in_cache/generated.py $CASE >> "$O/times.txt" 2>> "$O/errors.txt" || echo "exit $? $CASE" >> "$O/times.txt"
    done
  done
done <<'C'
slices 256 176 8
slices 192 208 8
slices 192 220 8
slices 96 352 8
slices 64 416 8
slices 256 256 8
volume 88 104 2
volume 96 96 4
volume 128 128 4
slices 256 192 8
C
echo done > "$O/done.txt"
