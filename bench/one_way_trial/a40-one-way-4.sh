#!/bin/bash
# Regular EPI given as the acquired lines alone: whole transforms as before, and short
# ones with 12 and 4 coils a call. About 3 minutes of the card.
# CODE: a copy of the code at 1a210417, only read. HERE: a new folder with this folder's
# files.   bash a40-one-way-4.sh CODE HERE
CODE=$1 HERE=$2; export OUT=$HERE/out; mkdir "$OUT" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
# The code's Python files with those of the trial, and links to its libraries.
mkdir -p "$HERE/bench" "$HERE/src/mrlang" "$HERE/kernels" || exit 1
for f in "$CODE"/src/mrlang/*; do [ "$(basename "$f")" = _kernels ] || [ "$(basename "$f")" = __pycache__ ] || cp -r "$f" "$HERE/src/mrlang/"; done
cp "$HERE"/overlay/mrlang/*.py "$HERE/src/mrlang/" && cp "$HERE/one_way.py" "$HERE/bench/" || exit 1
ln -s "$CODE/src/tests" "$HERE/src/tests"; ln -s "$CODE/src/mrlang/_kernels" "$HERE/src/mrlang/_kernels"
for f in "$CODE"/src/mrlang/_kernels/*; do [ "$(basename "$f")" = runtime_cuda.so ] || ln -s "$f" "$HERE/kernels/"; done
cp "$HERE/libs/runtime_cuda.so" "$HERE/kernels/" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
cat "$CODE/COMMIT" > "$OUT/commit.txt"
run() {
  S=$1; shift
  echo "{\"short\": \"$S\", \"asked\": \"$*\"}" >> "$OUT/one.jsonl"
  MRLANG_SHORT=$S flock ~/a40.lock timeout 90 python -u "$HERE/bench/one_way.py" "$@" >> "$OUT/one.jsonl" 2>> "$OUT/err.txt"
  E=$?; [ $E = 0 ] || echo "{\"failed\": \"$*\", \"exit\": $E}" >> "$OUT/one.jsonl"
}
new() { MRLANG_KERNELS=$HERE/kernels run 1 --beside "$HERE/libs/kernels_cuda.so" "$@"; }
for w in back there; do
  for c in col32 lam3d caipi2mm mb1mm hcp; do
    run 0 --way $w --case $c --listed
    new --way $w --case $c --listed --slab 12
  done
  for c in col32 lam3d; do new --way $w --case $c --listed --slab 4; done
  for c in caipi2mm hcp; do run 0 --way $w --case $c; new --way $w --case $c --slab 12; done
  new --way $w --case col32 --listed --slab 12 --profile
done
echo "# done" >> "$OUT/one.jsonl"
