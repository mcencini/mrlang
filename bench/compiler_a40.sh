#!/bin/bash
# What the compiler thread owes the A40, one lock a measurement.  For the queue
# (bench/a40_queue.sh): bash bench/compiler_a40.sh FOLDER [OLD], where FOLDER holds this
# tree and OLD the low_rank_cuda.so of the round before.
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$1/src
cd "$1" || exit 1
one() { flock ~/a40.lock timeout 400 python -u "$@"; }

echo "== code $(cat COMMIT 2>/dev/null)"
one -m pytest -q -p no:cacheprovider src/tests/test_igrog.py src/tests/test_low_rank_on_host.py \
  src/tests/test_places.py src/tests/test_items.py src/tests/test_layout.py 2>&1 | tail -n 15
for kind in plain phase real shots segments starts weights thin; do
  one bench/around_image.py --device cuda --only $kind
done
echo "-- passes in place of planes" && MRLANG_PLANES=0 one bench/around_image.py --device cuda --only thin
if [ -n "$2" ]; then
  mkdir -p tmp_old && ln -sf "$1"/src/mrlang/_kernels/* tmp_old/ && ln -sf "$2" tmp_old/low_rank_cuda.so
fi
for case in 4x256 5x256 6x256 7x192 8x256; do
  for gradient in "" --gradient; do
    [ -n "$2" ] && echo "-- before" && MRLANG_KERNELS=$1/tmp_old one bench/low_rank_step.py --only $case $gradient
    echo "-- now" && one bench/low_rank_step.py --only $case $gradient
  done
done
rm -rf tmp_old
