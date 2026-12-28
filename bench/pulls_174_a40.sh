#!/bin/bash
# Pull request 174 (coil maps inside the NUFFT) on the A40 against main:
#   pulls_174_a40.sh tests|2d|3d|rounds|seeds NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
with() { # the code's folder, then what to run
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$new/bench \
    flock ~/a40.lock timeout 1500 python -u "$@" 2>&1 | tail -n 300
}
case $1 in
tests)
  (cd "$new/src/mrlang/_kernels" && sha256sum nufft_*)
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new"/src/tests/test_nufft_on_host.py "$new"/src/tests/test_frontend.py -k 'nufft or map_bank or map_banks'
  for code in "$old" "$new"; do
    with "$code" "$new/bench/map_banks.py" small "$here/small" none
    with "$code" "$new/bench/one_kernel.py" radial
  done
  ;;
2d) for code in "$old" "$new"; do with "$code" "$new/bench/map_banks.py" 2d "$here/kept" none 512MiB 64MiB; done ;;
3d) for code in "$old" "$new"; do with "$code" "$new/bench/map_banks.py" 3d "$here/kept" none 1GiB 512MiB; done ;;
rounds)
  for code in "$old" "$new"; do
    python -u "$new/bench/round.py" run --lock ~/a40.lock --turns 1 --only normal-radial cg-radial cg-stack fit-bloch-radial \
      --src "$code/src" --out "$here/$(basename "$code").jsonl" 2>&1 | tail -n 30
  done
  ;;
seeds) # the fixed cases, then twenty minutes of fresh ones
  with "$new" "$new/src/tests/random_on_card.py"
  with "$new" "$new/src/tests/random_on_card.py" 740000 760000 --minutes 20
  ;;
esac
