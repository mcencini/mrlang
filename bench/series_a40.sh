#!/bin/bash
# GRAPPA over a series on the A40: the next frame brought ahead, and images through two
# arrays in turn. About a minute of the card. Arguments as grappa_whole_a40.sh.
CODE=$1 NEW=$2 LIB=$3 HERE=$4
mkdir -p "$HERE/src/mrlang" "$HERE/out" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW"/src/mrlang/*.py "$HERE/src/mrlang/" || exit 1
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f"); [ -e "$HERE/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || ln -s "$f" "$HERE/src/mrlang/$n"
done
cp -r "$NEW/bench" "$HERE/bench"; ln -s "$CODE/src/tests" "$HERE/src/tests"
cp "$NEW/src/tests/test_files.py" "$HERE/test_files.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
OUT=$HERE/out/series.jsonl
run() {
  echo "{\"asked\": \"$*\"}" >> "$OUT"
  flock ~/a40.lock timeout 90 python -u "$HERE/bench/grappa_whole.py" --beside "$LIB" "$@" >> "$OUT" 2>> "$HERE/out/err.txt"
  E=$?; [ $E = 0 ] || echo "{\"failed\": \"$*\", \"exit\": $E}" >> "$OUT"
}
flock ~/a40.lock timeout 90 python -m pytest -q -p no:cacheprovider "$HERE/test_files.py" -k card 2>&1 | tail -15 >> "$HERE/out/tests.txt"
run --case col32 --frames 24 --lines
run --case col32
run --case lam3d --frames 24 --lines
run --case mb1mm --frames 100 --lines
echo "# done" >> "$OUT"
