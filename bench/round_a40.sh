#!/bin/bash
# The benchmark of every merge on Aleatico2 (bench/round.py), started there:
#
#   tmux new-session -d -s mrlang-a40-round \
#     "bash ~/mrlang-a40/round/bench/round_a40.sh NEW EARLIER [--only CASE ..]"
#
# NEW, EARLIER: folders with a copy of the code and its COMMIT file, below ~/mrlang-a40;
# they are only read.  The cases are those beside this script, so ~/mrlang-a40/round needs
# bench/, src/tests/ and tools/ only (1 MB).  Results: ~/mrlang-a40/round/results/.  The
# lock is given back every minute: 36 processes, longer where others use the card too.
#
# First src/tests/random_on_card.py, into NEW.check.txt: times of wrong images say
# nothing, so nothing is timed where it fails.  Not again with --only.
A=$HOME/mrlang-a40 OWN=$(cd "$(dirname "$0")" && pwd)
name() { head -c 8 "$A/$1/COMMIT" | tr -d '[:space:]'; }
NEW=$(name "$1") || exit 1
OUT=$OWN/../results
mkdir -p "$OUT"
prlimit --core=1:1 --pid $$
. "$A/env.sh"
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
more=()
if [ -n "$2" ]; then
  more=(--before "$A/$2/src")
  [ -s "$OUT/$(name "$2").jsonl" ] && more+=(--against "$OUT/$(name "$2").jsonl")
fi
CHECK=$OWN/../src/tests/random_on_card.py
if [ $# -le 2 ]; then
  (cd "$(dirname "$CHECK")" && PYTHONPATH=$A/$1/src nice -n 5 python -u "$CHECK" \
    --lock ~/a40.lock) > "$OUT/$NEW.check.txt" 2>&1
  code=$?
  if [ $code -ne 0 ]; then
    echo "# not timed: random_on_card.py failed, exit $code, see $NEW.check.txt" |
      tee "$OUT/$NEW.txt"
    exit 1
  fi
fi
nice -n 5 python -u "$OWN/round.py" run --lock ~/a40.lock --src "$A/$1/src" \
  --out "$OUT/$NEW.jsonl" "${more[@]}" "${@:3}" > "$OUT/$NEW.txt" 2>&1
echo "# done, exit $?" >> "$OUT/$NEW.txt"
