#!/bin/bash
# Pull request 205, passes compiled once: rounds|flat|fixed|fresh|cards NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
set -o pipefail
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
b=$new/bench t=$new/src/tests
with() {
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$t:$b flock ~/a40.lock timeout 3000 python -u "$@" 2>&1 | tail -n 200
}
case $1 in
rounds)
  for budget in "" 1GiB; do
    [ -n "$budget" ] && export MRLANG_MEMORY_BUDGET=$budget
    for code in "$old" "$new"; do
      python -u "$b/round.py" run --lock ~/a40.lock --turns 2 --src "$code/src" --out "$here/$(basename "$code")$budget.jsonl" 2>&1 | tail -n 60
    done
    echo "== budget ${budget:-none}"
    python "$b/round.py" compare "$here/$(basename "$old")$budget.jsonl" "$here/$(basename "$new")$budget.jsonl"
  done
  ;;
flat) for code in "$old" "$new" "$old" "$new"; do with "$code" "$b/small_flat.py" "$here/kept"; done ;;
fixed) with "$new" "$t/random_on_card.py" ;;
fresh) with "$new" "$t/random_on_card.py" 975000 995000 --minutes 30 ;;
cards) with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$t/test_plane_in_cache.py" "$t/test_line_sizes.py" "$t/test_frontend.py" ;;
esac
