#!/bin/bash
# One code folder on the A40, a part a job of the queue (bench/a40_queue.sh), so that
# pull requests can be told apart:
#   pulls_a40.sh PART FOLDER     # the folder relative to ~/mrlang-a40
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1
code=$HOME/mrlang-a40/$2 here=$PWD # each job has a folder of its own to write to
cd "$code/bench" || exit 1
export PYTHONPATH=$code/src:$code/src/tests:$code/bench
on() {
  echo "== $(cat "$code/COMMIT"): $*"
  flock ~/a40.lock timeout 300 python -u "$@" 2>&1
}
suite() { on -m pytest -q -rfs --tb=short -p no:cacheprovider "$@"; }
case $1 in
solves) on odd_solves.py ;; # odd lengths, with and without a budget
tests) suite ../src/tests/test_native_solvers.py ;;
bench)
  python -u round.py run --lock ~/a40.lock --only fista-llr-lines --out "$here/round.jsonl"
  for kind in phase real shots; do
    on around_image.py --device cuda --only $kind
  done
  ;;
esac
