#!/bin/bash
# Pull request 186 (maps for each coefficient inside the compiler's gridding): small|3d|fixed|fresh NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
set -o pipefail
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD b=$HOME/mrlang-a40/$2/bench
with() {
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$b flock ~/a40.lock timeout 3000 python -u "$@" 2>&1 | tail -n 500
}
both() { for code in "$old" "$new"; do with "$code" "$@"; done; }
case $1 in
small)
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new/src/tests/test_gridded.py"
  both "$b/map_banks.py" small "$here/small" none
  both "$b/seeds_on_card.py" encodings 943000 943240
  ;;
3d) both "$b/map_banks.py" 3d "$here/kept" none 1GiB 256MiB ;;
fixed) with "$new" "$new/src/tests/random_on_card.py" ;;
fresh) with "$new" "$new/src/tests/random_on_card.py" 980000 999000 --minutes 15 ;;
esac
