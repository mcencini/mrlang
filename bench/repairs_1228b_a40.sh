#!/bin/bash
# The second set of repairs on the A40: PART NEW OLD, folders under ~/mrlang-a40.
#   odd|odd-tests (195), few|few-tests (200), shots (193), fixed (all)
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
set -o pipefail
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3
on() { # the code's folder, then what to run
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$code/src/tests:$new/bench flock ~/a40.lock timeout 3000 python -u "$@" 2>&1 | tail -n 200
}
tests() { on "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$@"; }
odd() { on "$new" "$new/bench/odd_solves.py" --budgets none,512MiB "$@"; }
case $1 in
odd)
  for solve in cg-lines fista-wavelet-lines admm-tv-lines gradient; do
    odd --only 135 --solve $solve
    for way in default plain callbacks; do odd --only 255 --way $way --solve $solve; done
  done
  ;;
odd-tests) tests "$new/src/tests/test_frontend.py" -k odd_lengths ;;
few) for code in "$old" "$new" "$old" "$new"; do on "$code" "$new/bench/few_samples.py" --device cuda; done ;;
few-tests) tests "$new/src/tests/test_joint.py" "$new/src/tests/test_echoes.py" ;;
shots) for code in "$old" "$new"; do (cd "$code/src/tests" && on "$code" "$new/bench/shots_ways.py"); done ;;
fixed) on "$new" "$new/src/tests/random_on_card.py" ;;
esac
