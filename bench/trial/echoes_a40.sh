#!/bin/bash
# Echo trains with a field map: runs of 10 lines beside runs of 8. About a minute of the
# card. CODE: folder with src of the eleventh round, only read. NEW: bench of the branch.
CODE=$1 NEW=$2 HERE=$3
mkdir "$HERE" || exit 1
mkdir "$HERE/src" "$HERE/out"
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW/bench" "$HERE/bench"
ln -s "$CODE/src/mrlang" "$HERE/src/mrlang"; ln -s "$CODE/src/tests" "$HERE/src/tests"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
OUT=$HERE/out/echoes.jsonl
run() {
  flock ~/a40.lock timeout 120 python -u "$HERE/bench/card_echoes.py" --one "$1" --case "$2" --kernels "$HERE/bench/trial" >> "$OUT" 2>> "$HERE/out/err.txt" ||
    echo "{\"failed\": \"$1 $2\"}" >> "$OUT"
}
for w in 3x8-80 3x8-104-10 4x8-112-10 4x8-128-10 6x8-168-10 6x8-208-10 6x8-168 3x8-80; do run $w col32; done
for c in lam3d caipi2mm hcp mb1mm; do for w in 3x8-80 3x8-104-10 4x8-112-10; do run $w $c; done; done
echo "# done" >> "$OUT"
