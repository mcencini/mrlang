#!/bin/bash
# Pull request 172 (arrays lent once, and only where no view of them is alive) on the A40
# against round sixteen:  pulls_172_a40.sh seeds|uncached|times NEW OLD
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
with() { # the code's folder, then what to run
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT"): ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$new/src/tests:$new/bench \
    flock ~/a40.lock timeout 1200 python -u "$@" 2>&1 | tail -n 150
}
suite() { with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$@"; }

cat >"$here/two_priors.py" <<'P'
"""Seed 730340, ADMM with LocallySparse and a wavelet: five solves in one process."""
import copy, os, sys, time
os.environ.setdefault("MRLANG_WISDOM", "0")
import mrlang as mr, random_on_card, torch
import test_random_encodings as encodings, test_random_solves as solves
from card_memory import peak
at, a, N, b, priors, how = solves.case(730340, random_on_card.draw)
rho, volume = 0.5 * how["most"], 16 * b.numel()
x0 = b / how["most"] * torch.exp(1j * b.abs())
A = encodings.made(at, encodings.in_single(a))
start = [v.to(torch.complex64) for v in (b, x0)]
for iters in (1, 2, 5):
    want = solves.admm(N, b, copy.deepcopy(priors), [rho] * iters, 1.0, x0)
    for budget in (None, 32, 24, 16, 12, 8):
        at["budget"] = budget
        def run():
            return mr.admm(A.N, start[0], copy.deepcopy(priors), rho=rho, iters=iters,
                           alpha=1.0, x0=start[1], cg_iters=60, cg_tol=1e-7)
        name = f"iters {iters}, " + (f"{budget * volume / 2**20:.0f} MiB" if budget else "free")
        try:
            off, took = [], []
            with solves.around(at, b):
                for _ in range(5):
                    torch.cuda.synchronize()
                    begun = time.perf_counter()
                    got = run()
                    torch.cuda.synchronize()
                    took.append(1e3 * (time.perf_counter() - begun))
                    off.append(float((got - want).norm() / want.norm()))
                most = peak(run)
            print(f"{name}: off", *(f"{v:.1e}" for v in off), f"| {min(took):.1f} ms,"
                  f" tensors {most[0]:.1f} MiB, driver {most[1]:.1f} MiB", flush=True)
        except Exception as e:
            print(f"{name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
P

case $1 in
seeds)
  suite "$new"/src/tests/test_pool_lending.py
  for code in "$old" "$new"; do with "$code" two_priors.py; done
  with "$new" "$new"/src/tests/random_on_card.py 730340 730340 730340 730340 730340 730340
  with "$new" "$new"/src/tests/random_on_card.py 730318 730341
  ;;
uncached) # freed memory goes back to the card, so that whoever still reads it is caught
  export PYTORCH_NO_CUDA_MEMORY_CACHING=1
  for code in "$old" "$new"; do with "$code" two_priors.py; done
  suite "$new"/src/tests/test_native_solvers.py
  ;;
times)
  for code in "$old" "$new"; do
    python -u "$new/bench/round.py" run --lock ~/a40.lock --turns 1 \
      --src "$code/src" --out "$here/$(basename "$code").jsonl" 2>&1 | tail -n 30
  done
  ;;
esac
