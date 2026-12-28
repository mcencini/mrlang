#!/bin/bash
# What the repairs of known slow cases ask of the A40: repairs_1228_a40.sh inr|shots CODE
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
code=$HOME/mrlang-a40/$2
export PYTHONPATH=$code/src:$code/src/tests:$code/bench
echo "== $(cat "$code/COMMIT")"
run() {
  echo "-- ${*//$HOME\/mrlang-a40\//}"
  flock ~/a40.lock timeout 1500 python -u "$@" 2>&1 | tail -n 60
}
case $1 in
inr) for n in 128 256; do for more in "" --torch; do run "$code/bench/inr.py" step $n --device cuda $more; done; done ;;
shots) cd "$code/src/tests" && run "$code/bench/shots_ways.py" ;;
esac
