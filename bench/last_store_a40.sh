#!/bin/bash
# bench/last_store.py on the A40, as one script for the queue (bench/a40_queue.sh):
#   last_store_a40.sh FOLDER EARLIER     # code folders, relative to ~/mrlang-a40
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1
new=$HOME/mrlang-a40/$1 old=$HOME/mrlang-a40/$2
cd "$new/bench" || exit 1
on() { # the src folder, then what to run
  local src=$1
  shift
  echo "== $(cat "$src/COMMIT"): $*"
  PYTHONPATH=$src/src:$new/src/tests:$new/bench \
    flock ~/a40.lock timeout 300 python -u "$@" 2>&1
}
llr=fista-llr-lines-192x192x192-c8-r4-k24
variation=admm-tv-lines-192x192x192-c8
wavelet=fista-wavelet-lines-256x256x256-c8
on "$new" last_store.py product 4 192 8
on "$new" last_store.py product 4 192 8 24
on "$old" last_store.py product 4 192 8 24
on "$new" last_store.py product 1 192 8
on "$new" last_store.py product 1 256 8
for case in $llr $wavelet $variation frames; do
  on "$new" last_store.py solve $case
  on "$old" last_store.py solve $case
done
on "$new" by_kernel.py $llr $wavelet $variation
