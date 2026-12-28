#!/bin/bash
# Pull requests 178, 179, 183 and 187 on the A40, each alone against main:
#   pulls_1228_a40.sh PART NEW OLD, with the parts below; NEW holds bench/ and all tests
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
set -o pipefail
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_WISDOM=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
with() { # the code's folder, then what to run
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$new/bench \
    flock ~/a40.lock timeout 2400 python -u "$@" 2>&1 | tail -n 400
}
both() { for code in "$old" "$new"; do with "$code" "$@"; done; }
b=$new/bench
case $1 in
178-small) both "$b/seeds_on_card.py" encodings 941000 941240; both "$b/indexed_reads.py" small x ;;
178-2d) both "$b/indexed_reads.py" 2d "$here/kept" none 512MiB 64MiB ;;
178-flat) both "$b/indexed_reads.py" flat "$here/kept" none 512MiB ;;
178-3d) both "$b/indexed_reads.py" 3d "$here/kept" none 512MiB 64MiB; both "$b/indexed_reads.py" others "$here/kept" none ;;
179-small) both "$b/seeds_on_card.py" encodings 941300 941540; both "$b/wave_sets.py" small x ;;
179-2d) both "$b/wave_sets.py" 2d "$here/kept" none 512MiB 128MiB ;;
179-3d) both "$b/wave_sets.py" 3d "$here/kept" none 512MiB 128MiB ;;
183-small) both "$b/seeds_on_card.py" solves 942000 942240; both "$b/slab_tails.py" small ;;
183-large) both "$b/slab_tails.py" large none 512MiB 128MiB ;;
187-seeds) both "$b/long_seeds.py" ;;
187-times)
  both "$b/long_gradient.py" 64 cuda 40
  MRLANG_MEMORY_BUDGET=32MiB both "$b/long_gradient.py" 64 cuda 40
  both "$b/long_gradient.py" 192 cuda 40
  ;;
207) # the momentum of a gradient's own solve
  both "$b/long_seeds.py" 970006 970014 970074 970116
  with "$new" "$b/long_seeds.py" 977000-977059
  with "$new" "$b/long_seeds.py"
  both "$b/long_gradient.py" 192 cuda 40
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new/src/tests/test_native_solvers.py"
  ;;
212) # what FISTA says it holds
  for code in "$old" "$new"; do
    for n in 192 255; do
      with "$code" "$b/solves.py" wavelet $n 8 --device cuda --iters 30 --save "$here/$(basename "$code")-$n"
      with "$code" "$b/solves.py" wavelet $n 8 --device cuda --iters 30 --budget 512MiB --save "$here/$(basename "$code")-$n-512"
    done
    with "$code" "$b/solves.py" wavelet 192 8 --device cuda --iters 30 --budget 300MiB --save "$here/$(basename "$code")-192-300"
  done
  python - "$here" "$(basename "$old")" "$(basename "$new")" <<'END'
import sys, torch
here, old, new = sys.argv[1:]
for case in ("192", "192-512", "192-300", "255", "255-512"):
    a, b = (torch.load(f"{here}/{side}-{case}") for side in (old, new))
    print(case, "differs by", float((a - b).norm() / a.norm()))
END
  ;;
213) # weights by place
  grep -v '"where"' "$new/src/tests/bench_edges.py" >"$here/edges_without.py" # what main knows too
  both "$here/edges_without.py" cuda 256 256 256
  both "$here/edges_without.py" cuda 192 192 192
  with "$new" "$new/src/tests/bench_edges.py" cuda 256 256 256
  for code in "$old" "$new"; do
    python -u "$b/round.py" run --lock ~/a40.lock --turns 2 --only admm-tv-lines fista-wavelet-lines fista-llr-lines cg-lines-256 \
      --src "$code/src" --out "$here/$(basename "$code").jsonl" 2>&1 | tail -n 20
  done
  python "$b/round.py" compare "$here/$(basename "$old").jsonl" "$here/$(basename "$new").jsonl"
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new"/src/tests/test_robust.py \
    "$new"/src/tests/test_native_solvers.py "$new"/src/tests/test_step_gradients.py
  ;;
203) # primal-dual a few places at a time
  with "$old" "$b/primal_dual.py" cuda 192 256 --save "$here/main.pt"
  with "$new" "$b/primal_dual.py" cuda 192 256 --against "$here/main.pt"
  export MRLANG_MEMORY_BUDGET=512MiB
  with "$old" "$b/primal_dual.py" cuda 192 --against "$here/main.pt"
  with "$new" "$b/primal_dual.py" cuda 192 --against "$here/main.pt"
  unset MRLANG_MEMORY_BUDGET
  with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$new/src/tests/test_blocks.py" \
    -k "runs_as_the_solvers or learns_a_few or fixed_point_is_found or priors_with_memory or estimates_its_step"
  ;;
fixed) with "$new" "$new/src/tests/random_on_card.py" ;; # the 76 fixed cases
fresh) with "$new" "$new/src/tests/random_on_card.py" "$4" 990000 --minutes 15 ;;
rounds) # the benchmark of every merge
  for code in "$old" "$new"; do
    python -u "$b/round.py" run --lock ~/a40.lock --turns 1 --src "$code/src" --out "$here/$(basename "$code").jsonl" 2>&1 | tail -n 60
  done
  ;;
esac
