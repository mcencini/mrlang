#!/bin/bash
# One queue of scripts for a card that several people share, short trials beside long runs.
#
#   bash a40_queue.sh DIR add short|long NAME SCRIPT [MINUTES]   puts a copy in the queue
#   bash a40_queue.sh DIR list                                   what waits, runs, is done
#   bash a40_queue.sh DIR drop NAME                              takes a waiting one out
#   bash a40_queue.sh DIR run short|long                         runs them, for ever (tmux)
#
# Two runners, one for each kind, take the oldest script of theirs.  A script holds the
# card's lock only around what it times (`flock ~/a40.lock ...`), at most some minutes at a
# time: so a short trial gets in between two measurements of a long run and never waits
# for all of it.  The runner holds no lock itself.
#
# Each script runs in a folder of its own, DIR/done/NAME, with its text and log.txt, and is
# stopped after MINUTES (5 for a short one, 120 for a long one) and WAITS more, for the time
# it waits for the lock.  A runner waits while a program of somebody else computes on the
# card; IGNORED are known ones that do not count, and those of the same account never do.
set -u
ROOT=$(realpath -m "$1") WHAT=${2:-list}
IGNORED=${IGNORED:-llama-server} WAITS=${WAITS:-30}
export PYTHONFAULTHANDLER=1
mkdir -p "$ROOT"/{short,long,running,done,new}

foreign() { # programs of others on the card
  local pid name
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null |
    while IFS=, read -r pid name; do
      name=$(basename "${name# }")
      [[ " $IGNORED " == *" $name "* ]] && continue
      [ "$(stat -c %u "/proc/$pid" 2>/dev/null || id -u)" = "$(id -u)" ] || echo "$pid $name"
    done
}

case $WHAT in
add)
  kind=$3 name=$4 script=$5 minutes=${6:-}
  case $kind in short) most=5 ;; long) most=120 ;; *) echo "short or long"; exit 2 ;; esac
  minutes=${minutes:-$most}
  if [ "$kind" = short ] && [ "$minutes" -gt 5 ]; then echo "over 5 minutes is long"; exit 2; fi
  [[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "a name of letters, digits, . _ -"; exit 2; }
  if [ -e "$ROOT/done/$name" ] || compgen -G "$ROOT/*/*@$name@*.sh*" >/dev/null; then
    echo "$name is there already"; exit 2
  fi
  bash -n "$script" || exit 2
  file=$(date +%s%N)@$name@$minutes.sh
  cp "$script" "$ROOT/new/$file" && mv "$ROOT/new/$file" "$ROOT/$kind/$file"
  echo "$name: $(find "$ROOT/$kind" -name '*.sh' | wc -l) in the $kind queue"
  ;;
list)
  for at in running short long; do
    echo "$at:"
    find "$ROOT/$at" -name '*.sh*' -printf '%f\n' | sort | sed 's/^[0-9]*@\(.*\)@\([0-9]*\)\.sh.*$/  \1 (at most \2 min)/'
  done
  echo "done:"
  tail -n 10 "$ROOT/done.txt" 2>/dev/null | sed 's/^/  /'
  ;;
drop)
  find "$ROOT/short" "$ROOT/long" -name "*@$3@*.sh" -print -delete
  ;;
run)
  kind=$3
  [[ $kind == short || $kind == long ]] || { echo "short or long"; exit 2; }
  exec 9>"$ROOT/$kind.runner"
  flock -n 9 || { echo "a $kind runner is there already"; exit 1; }
  prlimit --core=1:1 --pid $$ 2>/dev/null
  [ -f "$ROOT/../env.sh" ] && . "$ROOT/../env.sh"
  rm -f "$ROOT"/running/*-"$kind" # of a runner that is gone
  while :; do
    next=$(find "$ROOT/$kind" -name '*.sh' -printf '%f\n' | sort | head -n 1)
    if [ -z "$next" ] || [ -n "$(foreign)" ]; then sleep "${PAUSE:-10}"; continue; fi
    mv "$ROOT/$kind/$next" "$ROOT/running/$next" 2>/dev/null || continue
    rest=${next#*@} name=${rest%@*} minutes=${rest##*@} minutes=${minutes%.sh}
    folder=$ROOT/done/$name began=$SECONDS
    mkdir -p "$folder"
    mv "$ROOT/running/$next" "$folder/script.sh"
    touch "$ROOT/running/$next-$kind"
    # Its own group of processes: all of it stops with it.  Not the runner's lock file.
    (cd "$folder" && timeout -k 30 "$((minutes + WAITS))m" bash script.sh) >"$folder/log.txt" 2>&1 9>&- </dev/null
    code=$?
    [ $code = 124 ] && why=" (stopped, over $minutes + $WAITS min)" || why=
    echo "$code" >"$folder/exit"
    echo "$(date '+%F %T') $name: exit $code$why, $((SECONDS - began)) s" >>"$ROOT/done.txt"
    rm -f "$ROOT/running/$next-$kind"
  done
  ;;
*) echo "add, list, drop or run"; exit 2 ;;
esac
