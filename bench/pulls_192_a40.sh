#!/bin/bash
# Pull request 192 (a few places at a time by the planner's seconds): around|tests|seeds|rounds NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD b=$HOME/mrlang-a40/$2/bench
export PYTHONPATH=$new/src:$new/src/tests:$b
echo "== $(cat "$new/COMMIT")"
run() {
  echo "-- wisdom ${MRLANG_WISDOM##*/}: ${*//$HOME\/mrlang-a40\//}"
  flock ~/a40.lock timeout 3000 python -u "$@" 2>&1 | tail -n 300
}
case $1 in
around)
  MRLANG_WISDOM=0 run "$b/around_image.py" --device cuda --only plain phase real shots
  MRLANG_WISDOM=$here/wisdom run "$b/around_image.py" --device cuda --only plain phase real shots
  ;;
tests) MRLANG_WISDOM=0 run -m pytest -q -rfs --tb=short -p no:cacheprovider "$new"/src/tests/test_places.py "$new"/src/tests/test_layout.py -k "cuda or card" ;;
seeds)
  MRLANG_WISDOM=0 run "$b/seeds_on_card.py" solves 951000 951200
  MRLANG_WISDOM=0 run "$new/src/tests/random_on_card.py" 951000 951200
  ;;
rounds)
  for code in "$old" "$new"; do
    python -u "$b/round.py" run --lock ~/a40.lock --turns 1 --src "$code/src" --out "$here/$(basename "$code").jsonl" \
      --only cg-lines cg-epi cg-epi-field cg-stack cg-radial fista-wavelet-lines admm-tv-lines fista-llr-lines 2>&1 | tail -n 60
  done
  ;;
esac
