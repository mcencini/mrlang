#!/bin/bash
# The benchmark of every merge on Aleatico2 (bench/round.py), started there:
#
#   tmux new-session -d -s mrlang-a40-round \
#     "bash ~/mrlang-a40/rounds/NEW/bench/round_a40.sh NEW [EARLIER]"
#
# NEW, EARLIER: commits (8 digits) whose code lies in ~/mrlang-a40/rounds/<commit>, each
# with its COMMIT file.  The cases are those of NEW's own bench/, or of the copy whose
# script this is.  Results and what is said about them: ~/mrlang-a40/rounds/results/.
# The lock is taken for a process at a time, 36 of them, some 10 minutes in all.
R=$HOME/mrlang-a40/rounds OWN=$(cd "$(dirname "$0")" && pwd)
NEW=$1 EARLIER=$2
prlimit --core=1:1 --pid $$
. ~/mrlang-a40/env.sh
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R/results"
free=$(df --output=avail -BG "$HOME" | tail -n 1 | tr -dc 0-9)
[ "$free" -ge 8 ] || { echo "only $free GB of disk free"; exit 1; }
more=()
[ -s "$R/results/$EARLIER.jsonl" ] && more+=(--against "$R/results/$EARLIER.jsonl")
[ -d "$R/$EARLIER/src" ] && [ -n "$EARLIER" ] && more+=(--before "$R/$EARLIER/src")
nice -n 5 python -u "$OWN/round.py" run --lock ~/a40.lock --src "$R/$NEW/src" \
  --out "$R/results/$NEW.jsonl" "${more[@]}" > "$R/results/$NEW.txt" 2>&1
echo "# done, exit $?" >> "$R/results/$NEW.txt"
