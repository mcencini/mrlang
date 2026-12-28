#!/bin/bash
# Pull request 202 (reads before writes in the last stores): rounds|step|tests|seeds NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
set -o pipefail
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD b=$HOME/mrlang-a40/$2/bench
with() {
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT") step inside ${MRLANG_STEP_INSIDE:-default}: ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$b flock ~/a40.lock timeout 3000 python -u "$@" 2>&1 | tail -n 300
}
cases="fista-llr-lines normal-cine normal-epi cg-epi normal-lines cg-lines admm-tv-lines fista-wavelet-lines"
round() { # the code's folder, the file
  python -u "$b/round.py" run --lock ~/a40.lock --turns 2 --only $3 --src "$1/src" --out "$here/$2.jsonl" 2>&1 | tail -n 60
}
case $1 in
rounds)
  round "$old" old "$cases"
  round "$new" new "$cases"
  python "$b/round.py" compare "$here/old.jsonl" "$here/new.jsonl"
  ;;
step)
  for inside in 1 0; do
    export MRLANG_STEP_INSIDE=$inside
    for code in "$old" "$new"; do
      echo "== $(cat "$code/COMMIT") step inside $inside"
      round "$code" "$(basename "$code")-$inside" fista-llr-lines
      with "$code" "$b/last_store.py" solve frames
    done
  done
  ;;
tests)
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new"/src/tests/test_columns_on_host.py "$new"/src/tests/test_line_sizes.py
  with "$new" "$new/src/tests/random_on_card.py"
  ;;
seeds) with "$new" "$new/src/tests/random_on_card.py" 952000 952200 ;;
esac
