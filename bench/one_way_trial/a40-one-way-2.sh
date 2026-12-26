#!/bin/bash
# Samples to image and back for regular EPI: coils a call, and the time of every launch. About 2 minutes of the card.
# CODE: a copy of the code, only read. HERE: a new folder with one_way.py and libs/,
# the libraries to try in place of CODE's.   bash a40-one-way-2.sh CODE HERE
CODE=$1 HERE=$2; export OUT=$HERE/out; mkdir "$OUT" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$CODE/src:$CODE/src/tests
cat "$CODE/COMMIT" > "$OUT/commit.txt"
run() {
  flock ~/a40.lock timeout 90 python -u "$HERE/one_way.py" "$@" >> "$OUT/one.jsonl" 2>> "$OUT/err.txt"
  E=$?; [ $E = 0 ] || echo "{\"failed\": \"$*\", \"exit\": $E}" >> "$OUT/one.jsonl"
}
# CODE's libraries, with the new ones in their place.
mkdir "$HERE/kernels" && ln -s "$CODE"/src/mrlang/_kernels/* "$HERE/kernels/" && cp -f --remove-destination "$HERE"/libs/*.so "$HERE/kernels/" || exit 1
new() { MRLANG_KERNELS=$HERE/kernels run "$@"; }
for w in back there; do
  new --way $w --profile
  for s in 1 4 12; do new --way $w --slab $s; done
  run --way $w
done
new --way back --slab 12 --profile
for c in lam3d mb1mm hcp caipi2mm; do for w in back there; do run --way $w --case $c; new --way $w --case $c; done; done
for c in col32 lam3d; do run --way grappa --case $c; new --way grappa --case $c; done
echo "# done" >> "$OUT/one.jsonl"
