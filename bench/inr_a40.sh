#!/bin/bash
# bench/inr.py on the A40, as one script for the queue (bench/a40_queue.sh):
#   inr_a40.sh FOLDER     # the code folder, relative to ~/mrlang-a40
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1
new=$HOME/mrlang-a40/$1
cd "$new/bench" || exit 1
export PYTHONPATH=$new/src:$new/src/tests:$new/bench
on() {
  echo "== $(cat "$new/COMMIT"): $*"
  flock ~/a40.lock timeout 300 python -u "$@" 2>&1
}
on -m pytest -q -p no:cacheprovider ../src/tests/test_inr.py
for n in 128 256; do
  on inr.py step $n --device cuda
  on inr.py step $n --device cuda --torch
done
on inr.py image 256 --device cuda --only inr "variation, weighted" --l1 2e-2
