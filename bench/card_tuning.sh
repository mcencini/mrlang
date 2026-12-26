# Kernels fitted to the card, on the A40 (PR 90, thread "Tune GPU kernels to each card").
# ~/mrlang-a40/tuning/       the code of that merge commit
#   src/mrlang/_kernels/     the libraries of the build thread's merge commit (new)
#   old/                     copy of _kernels/ with kernels, models, lines, lines_fast, paired and
#                            callbacks _cuda.so of ee8f553 in their place
# One variant a process; every line gives time and whole-card peak together.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; R=$HOME/mrlang-a40/tuning; export PYTHONPATH=$R/src; cd $R
O=$HOME/mrlang-a40/runs/tuning; mkdir -p $O; rm -f $O/wisdom.json
run() { flock ~/a40.lock timeout 900 "$@"; }
( cat COMMIT; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv ) > $O/start.txt

# The eight tests that call what the A40's bartorch (0.0.55) does not have yet
# (cg_tol, step_ratio, data_scaling); they stop before any result.
B=src/tests/test_against_bartorch.py
OLD="--deselect $B::test_the_steps_as_layers[admm-False] --deselect $B::test_the_steps_as_layers[admm-True]
  --deselect $B::test_the_steps_as_layers[pridu-False] --deselect $B::test_the_steps_as_layers[pridu-True]
  --deselect $B::test_the_fixed_point_of_a_step[admm] --deselect $B::test_the_fixed_point_of_a_step[pridu]
  --deselect $B::test_infimal_convolution_with_scales[TV] --deselect $B::test_infimal_convolution_with_scales[TGV]"

# 1. Right answers first. If this fails, stop and report.
( cd src; MRLANG_WISDOM=0 run python -m pytest -q -p no:cacheprovider $OLD tests/test_frontend.py tests/test_encodings_priors.py tests/test_against_bartorch.py tests/test_joint.py ) > $O/tests-rule.txt 2>&1 || { echo 'tests failed' > $O/done.txt; exit 1; }
( cd src; MRLANG_TEST_WISDOM=$O/wisdom-tests.json run python -m pytest -q -p no:cacheprovider tests/test_frontend.py -k "line or cartesian or shared" ) > $O/tests-found.txt 2>&1

way() { # name: old libraries, new ones by the rule, new ones with blocks found here
  unset MRLANG_KERNELS; export MRLANG_WISDOM=0
  case $1 in old) export MRLANG_KERNELS=$R/old;; found) export MRLANG_WISDOM=$O/wisdom.json;;
  esac; }
bench() { # way, output, command.  The card's memory is watched while the lock is ours.
  way $1; W=$1; T=$2; shift 2
  flock ~/a40.lock bash -c 'smi=$1; shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 20 > $smi & p=$!
    timeout 900 "$@"; echo "   exit $?"; kill $p' _ $O/smi "$@" >> $O/$T.txt 2>&1
  echo "   [$W lines=$MRLANG_LINES fast=$MRLANG_LINES_FAST block=$MRLANG_BLOCK: ${*:3}] whole card $(sort -n $O/smi | tail -1) MiB" >> $O/$T.txt; }

# 2. Volumes, each encoding, plain and line kernels; free memory, then 8 GB.
for B in "" "--budget 8G"; do for L in 0 1; do export MRLANG_LINES=$L
  for C in cartesian subspace wave igrog; do for W in old new found; do
    [ $L$W = 0found ] && continue
    bench $W volumes python src/tests/bench_encodings.py --case $C --only 192 $B; done; done
  for W in old new found; do [ $L$W = 0found ] && continue
    bench $W volumes python src/tests/bench_encodings.py --case cartesian --shape 32 432 496 $B; done
done; done; unset MRLANG_LINES

# 3. The gap to cuFFTDx: rank 4, our own transform against lines_fast_cuda.so.
for S in "192 192 192 --coils 4" "256 256 256 --coils 2"; do for B in "" "--budget 8G"; do for V in lines lines/4; do
  for W in old new found; do MRLANG_LINES_FAST=0 bench $W gap python src/tests/bench_lines.py --only $S --rank 4 --variants $V $B; done
  for W in old new; do bench $W gap python src/tests/bench_lines.py --only $S --rank 4 --variants $V $B; done
done; done; done

# 4. Flat images: every length, by the rule and with the blocks found.
export MRLANG_LINES=1
for W in old new found; do bench $W flat python bench/line_lengths.py cuda; done

# 5. What was found, and how long the trials took.
way found; python -c "import mrlang as mr; print(mr.wisdom.table())" > $O/blocks.txt
echo done > $O/done.txt
