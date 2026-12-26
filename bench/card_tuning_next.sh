# After card_tuning.sh: the changes made on top of PR 90's first part, on the A40.
# ~/mrlang-a40/tuning/       as card_tuning.sh left it: the libraries of 1c740b0 ("new")
# ~/mrlang-a40/tuning-next/  the code of this branch, and in src/mrlang/_kernels/ the
#                            _cuda.so of its CI artifacts ("next")
# "newfound", "nextfound": with the blocks found on this card.
# One variant a process; every line gives time and whole-card peak together.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; R=$HOME/mrlang-a40/tuning-next; export PYTHONPATH=$R/src; cd $R
O=$HOME/mrlang-a40/runs/tuning-next; mkdir -p $O
run() { flock ~/a40.lock timeout 900 "$@"; }
way() { unset MRLANG_KERNELS MRLANG_BLOCK; export MRLANG_WISDOM=0
  case $1 in new*) export MRLANG_KERNELS=$HOME/mrlang-a40/tuning/src/mrlang/_kernels;; esac
  case $1 in next[0-9]*) export MRLANG_BLOCK=${1#next};; esac
  case $1 in newfound) export MRLANG_WISDOM=$O/wisdom-new.json;; nextfound) export MRLANG_WISDOM=$O/wisdom.json;; esac; }
bench() { # way, output, command.  The card's memory is watched while the lock is ours.
  way $1; W=$1; T=$2; shift 2
  flock ~/a40.lock bash -c 'smi=$1; shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 20 > $smi & p=$!
    timeout 900 "$@"; echo "   exit $?"; kill $p' _ $O/smi "$@" >> $O/$T.txt 2>&1
  echo "   [$W lines=$MRLANG_LINES fast=$MRLANG_LINES_FAST block=$MRLANG_BLOCK: ${*:3}] whole card $(sort -n $O/smi | tail -1) MiB" >> $O/$T.txt; }

# The eight tests that call what the A40's bartorch (0.0.55) does not have yet
# (cg_tol, step_ratio, data_scaling); they stop before any result.
B=src/tests/test_against_bartorch.py
OLD="--deselect $B::test_the_steps_as_layers[admm-False] --deselect $B::test_the_steps_as_layers[admm-True]
  --deselect $B::test_the_steps_as_layers[pridu-False] --deselect $B::test_the_steps_as_layers[pridu-True]
  --deselect $B::test_the_fixed_point_of_a_step[admm] --deselect $B::test_the_fixed_point_of_a_step[pridu]
  --deselect $B::test_infimal_convolution_with_scales[TV] --deselect $B::test_infimal_convolution_with_scales[TGV]
  --deselect $B::test_overlapping_low_rank_blocks"

# The last one crashes now and then in bartorch's own step, on the processor
# (3 of 7 long passes): by itself here, and its end stops nothing.
( cd src; run python -m pytest -q -p no:cacheprovider tests/test_against_bartorch.py -k overlapping ) > $O/tests-overlapping.txt 2>&1

# 1. Right answers first; stop and report if one fails.
way next; ( cd src; run python -m pytest -q -p no:cacheprovider $OLD tests/test_frontend.py tests/test_encodings_priors.py tests/test_against_bartorch.py tests/test_joint.py tests/test_models.py tests/test_native_gauss_newton.py ) > $O/tests.txt 2>&1 || { echo 'tests failed' > $O/done.txt; exit 1; }
# The same with the blocks found on this card: line kernels, our own transform.
( cd src; MRLANG_LINES=1 MRLANG_LINES_FAST=0 MRLANG_TEST_WISDOM=$O/wisdom-tests.json run python -m pytest -q -p no:cacheprovider $OLD --deselect src/tests/test_frontend.py::test_the_line_libraries_are_here tests/test_frontend.py tests/test_encodings_priors.py tests/test_against_bartorch.py ) > $O/tests-found.txt 2>&1 || { echo 'tests failed' > $O/done.txt; exit 1; }
head -c 4000 $O/wisdom-tests.json >> $O/tests-found.txt

# 2. The line transform: flat images at ten lengths, then volumes.
export MRLANG_LINES=1
for W in new newfound next nextfound; do bench $W flat python bench/line_lengths.py cuda; bench $W flat python bench/line_lengths.py cuda volumes; done
for B in "" "--budget 8G"; do for W in new newfound next nextfound; do
  for C in cartesian subspace wave; do MRLANG_LINES_FAST=0 bench $W volumes python src/tests/bench_encodings.py --case $C --only 192 $B; done
  bench $W volumes python src/tests/bench_encodings.py --case cartesian --shape 32 432 496 $B
done; done; unset MRLANG_LINES

# 3. The gap to cuFFTDx, rank 4 (its time is in tuning.sh's gap.txt: way "new", fast on).
for S in "192 192 192 --coils 4" "256 256 256 --coils 2"; do for B in "" "--budget 8G"; do for V in lines lines/4; do
  for W in new newfound next nextfound; do MRLANG_LINES_FAST=0 bench $W gap python src/tests/bench_lines.py --only $S --rank 4 --variants $V $B; done
done; done; done

# 4. Threads to a block of the signal models: chosen by the runtime, then by hand.
for W in new next next128 next64 next32; do bench $W models python src/tests/bench_models.py cuda 256; done
# 5. The low-rank step and models backwards: blocks by the card's limits.
for W in new next; do for B in "" "--card 8G"; do bench $W low-rank python bench/low_rank_step.py $B; done
  bench $W fits python src/tests/bench_fits.py cuda; done
echo done > $O/done.txt
