#!/bin/bash
# What issue 151's pull requests of a round ask of the A40, a part a job of the queue
# (bench/a40_queue.sh), against the round before with the same scripts:
#   lists_a40.sh models|shots|slices|broadcast|readout NEW OLD   # relative to ~/mrlang-a40
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 MRLANG_JIT=0 TMPDIR=$PWD
new=$HOME/mrlang-a40/$2 old=$HOME/mrlang-a40/$3 here=$PWD
tests=$new/src/tests

with() { # the code's folder, then what to run: scripts and tests are always the new ones
  local code=$1
  shift
  echo "== $(cat "$code/COMMIT")${ROOM:+, budget $ROOM}: ${*//$HOME\/mrlang-a40\//}"
  PYTHONPATH=$code/src:$tests:$new/bench \
    flock ~/a40.lock timeout 600 python -u "$@" 2>&1 | tail -n "${LINES_KEPT:-60}"
}
suite() { with "$new" -m pytest -q -rfs --tb=short -p no:cacheprovider "$@"; }

cat >"$here/within.py" <<'P'
"""Runs a script within mr.memory(budget=$ROOM), and says what the process had of the
card at most, by the driver."""
import os, runpy, sys
import mrlang as mr
from round import Own
room = os.environ.get("ROOM", "none")
own = Own()
sys.argv = sys.argv[1:]
try:
    with mr.memory(budget=None if room == "none" else room):
        runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print("the whole process, by the driver:", round(own.stop()), "MiB")
P
cat >"$here/shots.py" <<'P'
import os
import mrlang as mr, bench_motion_generated as b
from card_memory import peak
measured = b.measured
def both(f, device, repeats):
    out = measured(f, device, repeats)
    out["peak tensor, driver MiB"] = [round(v, 1) for v in peak(f)]
    return out
b.measured = both
room, way = os.environ["ROOM"], os.environ["WAY"]
os.environ["MRLANG_SHOTS_BY_HAND"] = "1" if way == "hand" else "0"
with mr.memory(budget=None if room == "none" else room):
    b.one(os.environ["CASE"], way, "cuda", 12, 9)
P
cat >"$here/slices.py" <<'P'
import os, pathlib, statistics, time
import mrlang as mr, torch
from card_memory import peak
g = torch.Generator().manual_seed(151)
n, frames, slices, coils = 256, 24, 3, 8
maps = torch.randn(slices, coils, n, n, generator=g, dtype=torch.complex64).cuda()
mask = (torch.rand(frames, n, 1, generator=g) < 0.35).float().cuda()
turn = 6 * torch.rand(slices, n, 1, generator=g)
phase = torch.polar(torch.ones(slices, n, 1), turn).cuda()
room = os.environ["ROOM"]
with torch.no_grad(), mr.memory(budget=None if room == "none" else room):
    A = mr.Sense(maps, basis=(None,), mask=mask, slice_phase=phase)
    truth = torch.randn(A.ishape, generator=g, dtype=torch.complex64).cuda()
    N = A.N
    b = N(truth)
    run = lambda: mr.cg(N, b, iters=10, lam=0.1, tol=0)
    x = run()
    most, times = peak(run), []
    for _ in range(7):
        torch.cuda.synchronize()
        begun = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - begun))
    left = float((N(x) + 0.1 * x - b).norm() / b.norm())
    kept, x = pathlib.Path(f"slices-{room}.pt"), x.cpu()
    off = "stored" if not kept.exists() else float((x - torch.load(kept)).norm() / x.norm())
    if off == "stored":
        torch.save(x, kept)
    print(f"CG of 10 steps {statistics.median(times):.2f} ms (least {min(times):.2f}),"
          f" peak tensor {most[0]:.0f} MiB, driver {most[1]:.0f} MiB, residual {left:.2e},"
          f" off the round before: {off}")
P
cat >"$here/broadcast.py" <<'P'
import torch
from test_random_encodings import differences, draw
def card(seed, budget):
    at, a = draw(seed)
    at["budget"] = budget
    move = lambda v: v.cuda() if isinstance(v, torch.Tensor) else v
    return at, {k: [move(i) for i in v] if k == "basis" else move(v) for k, v in a.items()}
for seed in (410290, 450175):
    for budget in (None, 0.5):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            off, close = differences(seed, draw=lambda s: card(s, budget))[:2]
            good = "right" if max(off.values()) < close else "WRONG"
        except Exception as e:  # what the round before says
            off, close, good = f"{type(e).__name__}: {str(e)[:200]}", None, "FAILED"
        most = torch.cuda.max_memory_allocated() / 2**20
        print(good, seed, budget, off, close, f"peak tensor {most:.1f} MiB")
P

case $1 in
models)
  suite "$tests"/test_joint.py "$tests"/test_series.py "$tests"/test_joint_series.py \
    "$tests"/test_models.py
  for ROOM in none 512MiB; do
    export ROOM
    for code in "$old" "$new"; do
      with "$code" within.py "$new/bench/few_samples.py" --device cuda --room 8 16 32
      with "$code" within.py "$new/bench/way_back.py" --device cuda --by-hand
      with "$code" within.py "$new/bench/repeated_train.py" cuda keep="$here/repeated-$ROOM.pt"
    done
  done
  ;;
shots)
  suite "$tests"/test_lined_on_host.py "$tests"/test_rigid.py "$tests"/test_turns_on_host.py
  for ROOM in none 512MiB; do
    for WAY in hand shots; do
      for CASE in 'three shots, normal' 'three shots of random lines, normal'; do
        export ROOM WAY CASE
        echo "-- $CASE, $WAY"
        with "$new" shots.py
      done
    done
  done
  ROOM= with "$new" "$tests/bench_motion_generated.py" --device cuda --coils 12
  ;;
slices)
  suite "$tests"/test_items.py "$tests"/test_slices_and_axes.py "$tests"/test_lattice.py \
    "$tests"/test_schedules.py "$tests"/test_rules.py "$tests"/test_wave.py
  suite "$tests"/test_native_solvers.py
  for ROOM in none 512MiB; do
    export ROOM
    for code in "$old" "$new"; do with "$code" slices.py; done
  done
  ;;
broadcast) for code in "$old" "$new"; do with "$code" broadcast.py; done ;;
readout)
  for rank in 1 4; do
    for budget in none 512MiB; do
      more=(--device cuda --depth 64 --size 128 --rank $rank)
      [ $budget = none ] || more+=(--budget $budget)
      kept=$here/readout-$rank-$budget.pt
      with "$new" "$new/bench/readout_weights.py" "${more[@]}" --way explicit --save "$kept"
      with "$new" "$new/bench/readout_weights.py" "${more[@]}" --way carried --compare "$kept"
    done
  done
  ;;
esac
