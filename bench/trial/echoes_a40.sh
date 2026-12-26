#!/bin/bash
# Total variation with and without a field map, for real images in half the memory.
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
# The solvers and the rules of the branch.
for f in "$NEW"/bench/trial/solver/*.so.xz; do
  n=$(basename "$f" .xz); rm "$HERE/src/mrlang/_kernels" 2>/dev/null
  if [ ! -d "$HERE/src/mrlang/_kernels" ]; then
    mkdir "$HERE/src/mrlang/_kernels"
    for k in "$CODE"/src/mrlang/_kernels/*; do ln -s "$k" "$HERE/src/mrlang/_kernels/"; done
  fi
  rm -f "$HERE/src/mrlang/_kernels/$n"; xz -dc "$f" > "$HERE/src/mrlang/_kernels/$n"; chmod +x "$HERE/src/mrlang/_kernels/$n"
done
sha256sum "$HERE"/src/mrlang/_kernels/{solvers_cuda,rewrite_cpu}.so > "$HERE/out/sums.txt"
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
cp "$NEW"/src/tests/test_{line_times,partial_fourier}.py "$HERE/"
cat > "$HERE/conftest.py" <<P
import sys
sys.path.insert(0, "$HERE/bench")
import card_echoes
card_echoes.beside("3x8-80", "$T")
P
PYTHONPATH=$HERE/src:$HERE/src/tests flock ~/a40.lock timeout 120 python -m pytest -q -p no:cacheprovider "$HERE/test_line_times.py" "$HERE/test_partial_fourier.py" -k "card or cuda" --tb=line > "$HERE/out/tests-whole.txt" 2>&1; tail -40 "$HERE/out/tests-whole.txt" > "$HERE/out/tests.txt"
for s in tv tv-field tv tv-field; do
  run "$HERE/old" epi_whole.py --step $s
  run "$HERE" epi_whole.py --step $s --echoes 3x8-80 "$T"
done
echo "# done" >> "$OUT"
