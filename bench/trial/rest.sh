#!/bin/bash
# rest.sh: what run.sh left: echo trains with a field map beside other things, long trains, and slabs from the
# host.  Lies in NEW/bench/trial; CODE is the round whose libraries are used, only read.
NEW=$(cd "$(dirname "$0")/../.." && pwd) CODE=$(cat "$NEW/CODE")
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
for f in "$CODE"/src/mrlang/_kernels/*; do
  n=$(basename "$f"); mkdir -p "$NEW/src/mrlang/_kernels"
  [ -e "$NEW/src/mrlang/_kernels/$n" ] || ln -s "$f" "$NEW/src/mrlang/_kernels/$n"
done
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f")
  [ -e "$NEW/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || [ "${n%.py}" != "$n" ] || ln -s "$f" "$NEW/src/mrlang/$n"
done
# The loop in C++ is part of this library.
ln -sfn "$NEW/bench/trial/call_cpu_x86-64-v4.so" "$NEW/src/mrlang/_kernels/call_cpu_x86-64-v4.so"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
new=$NEW/src:$NEW/src/tests old=$CODE/src:$CODE/src/tests
cd "$NEW" && cat COMMIT CODE
card() { flock ~/a40.lock timeout 150 "$@" 2>&1 | tail -n 12; }
E1="python -u bench/epi_beside.py --device cuda --check --kernels bench/trial/kernels_cuda.so"
for coils in 4 8 12; do PYTHONPATH=$new card $E1 long --shape 32 432 496 --coils $coils; done
for case in one frames echoes basis repeated sets sets-basis kernels; do
  PYTHONPATH=$new card $E1 $case --shape 16 256 256 --coils 8
done
for case in plane-64 plane-256 volume; do for way in new old new old; do
  echo "# $way"; PYTHONPATH=${!way} card python -u bench/slabs.py --device cuda $case
done; done
PYTHONPATH=$new card python -u -m pytest -q -p no:cacheprovider src/tests/test_line_times.py src/tests/test_coils.py src/tests/test_walk.py -k "cuda or walk or slab"
echo "# done"
