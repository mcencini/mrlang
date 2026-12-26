#!/bin/bash
# Samples to image and back for regular EPI: coils a call, and the time of every launch. About 2 minutes of the card.
# CODE: a copy of the code, only read. HERE: a new folder with one_way.py and libs/,
# the runtime and kernels to try in place of CODE's.   bash a40-one-way-3.sh CODE HERE
CODE=$1 HERE=$2; export OUT=$HERE/out; mkdir "$OUT" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$CODE/src:$CODE/src/tests
cat "$CODE/COMMIT" > "$OUT/commit.txt"
run() {
  flock ~/a40.lock timeout 90 python -u "$HERE/one_way.py" "$@" >> "$OUT/one.jsonl" 2>> "$OUT/err.txt"
  E=$?; [ $E = 0 ] || echo "{\"failed\": \"$*\", \"exit\": $E}" >> "$OUT/one.jsonl"
}
# CODE's libraries with the new runtime (transforms along the first axis in one launch).
mkdir "$HERE/kernels" && ln -s "$CODE"/src/mrlang/_kernels/* "$HERE/kernels/" && cp -f --remove-destination "$HERE/libs/runtime_cuda.so" "$HERE/kernels/" || exit 1
new() { K=$1; shift; MRLANG_KERNELS=$HERE/kernels run --beside "$HERE/libs/$K/kernels_cuda.so" "$@"; }
for w in back there; do
  for k in apart shared; do for s in 1 4 8 12; do new $k --way $w --slab $s; done; new $k --way $w --slab 12 --profile; done
  run --way $w --slab 4
  for c in lam3d mb1mm; do run --way $w --case $c --slab 4; for k in apart shared; do new $k --way $w --case $c --slab 4; new $k --way $w --case $c --slab 12; done; done
done
new shared --way grappa --slab 4
echo "# done" >> "$OUT/one.jsonl"
