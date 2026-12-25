# Lengths with an odd factor of 9 and more, done at once (once25) or as two (once7).  Usage: run.sh CODE_FOLDER
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; cd "$1/src" || exit 1
O=$HOME/mrlang-a40/runs/planes-odd; mkdir -p "$O"; rm -f "$O"/*.txt
one() { # name, library or none, planes or none, case
  printf '%-14s' "$1" >> "$O/times.txt"
  env MRLANG_WISDOM=0 $2 $3 flock ~/a40.lock timeout 300 python -u ../bench/plane_in_cache/generated.py $4 >> "$O/times.txt" 2>> "$O/errors.txt" || echo "exit $? $4" >> "$O/times.txt"
}
while read -r CASE; do
  for N in 25 7; do
    L="MRLANG_LINES=1 MRLANG_LINES_LIBRARY=$HERE/once$N.so"
    one "once$N planes" "$L" "" "$CASE"
    one "once$N passes" "$L" MRLANG_PLANES=0 "$CASE"
  done
  one "chosen" "" "" "$CASE"
done <<'C'
slices 256 144 8
slices 256 200 8
slices 256 224 8
slices 256 240 8
slices 128 288 8
slices 96 336 8
slices 96 360 8
slices 64 400 8
volume 120 120 2
volume 144 144 2
C
echo done > "$O/done.txt"
