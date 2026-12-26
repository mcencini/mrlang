#!/bin/bash
# Echo trains with a field map: solves for real images in half the memory, and series.
# Under a minute of the card. CODE: folder with src of the
# eleventh round and its libraries, only read. NEW: bench and src/mrlang/*.py of the branch.
CODE=$1 NEW=$2 HERE=$3
mkdir "$HERE" || exit 1
mkdir -p "$HERE/src/mrlang" "$HERE/old/src" "$HERE/out"
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp "$NEW"/src/mrlang/*.py "$HERE/src/mrlang/" || exit 1
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f"); [ -e "$HERE/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || ln -s "$f" "$HERE/src/mrlang/$n"
done
ln -s "$CODE/src/mrlang" "$HERE/old/src/mrlang"
for d in "$HERE" "$HERE/old"; do ln -s "$CODE/src/tests" "$d/src/tests"; cp -r "$NEW/bench" "$d/bench"; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
OUT=$HERE/out/echoes.jsonl
run() { # tree, script, arguments
  D=$1 S=$2; shift 2
  echo "{\"tree\": \"$(basename "$D")\", \"asked\": \"$*\"}" >> "$OUT"
  PYTHONPATH=$D/src:$D/src/tests flock ~/a40.lock timeout 120 python -u "$D/bench/$S" "$@" >> "$OUT" 2>> "$HERE/out/err.txt" ||
    echo "{\"failed\": \"$*\"}" >> "$OUT"
}
T=$HERE/bench/trial
# The card's tests, with the trial's kernels in front of the installed ones.
cp "$NEW/src/tests/test_line_times.py" "$HERE/test_line_times.py"
cat > "$HERE/conftest.py" <<P
import sys
sys.path.insert(0, "$HERE/bench")
import card_echoes
card_echoes.beside("3x8-80", "$T")
P
PYTHONPATH=$HERE/src:$HERE/src/tests flock ~/a40.lock timeout 120 python -m pytest -q -p no:cacheprovider "$HERE/test_line_times.py" -k "card or cuda" 2>&1 | tail -15 > "$HERE/out/tests.txt"
for s in cg-field series-field series normal-field; do
  [ $s = cg-field ] || run "$HERE/old" epi_whole.py --step $s
  run "$HERE" epi_whole.py --step $s --echoes 3x8-80 "$T"
done
run "$HERE" epi_whole.py --step cg-field --echoes 3x8-80 "$T"
echo "# done" >> "$OUT"
