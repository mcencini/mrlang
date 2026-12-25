# The gap to cuFFTDx, one change at a time, on the A40.
# ~/mrlang-a40/tuning-gap/  the code of this branch, in src/mrlang/_kernels/ the
#                           _cuda.so of tuning-next, and in variants/:
#   one96/lines_cuda.so  one kernel for all lengths, 96 registers (as before)
#   one64/lines_cuda.so  the same held to 64: long odd factors spill
#   split/lines_cuda.so  common lengths with kernels of their own at 64
#   straight/lines_cuda.so  split, and passes from the card's memory straight into
#                        registers and back; the three rank 4 forms alone
# One variant a process; every line gives time and whole-card peak together.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; R=$HOME/mrlang-a40/tuning-gap; export PYTHONPATH=$R/src; cd $R
O=$HOME/mrlang-a40/runs/tuning-gap; mkdir -p $O
lib() { export MRLANG_LINES_LIBRARY=$R/variants/$1/lines_cuda.so; W=$1; }
bench() { # output, command.  The card's memory is watched while the lock is ours.
  T=$1; shift
  flock ~/a40.lock bash -c 'smi=$1; shift
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 20 > $smi & p=$!
    timeout 900 "$@"; echo "   exit $?"; kill $p' _ $O/smi "$@" >> $O/$T.txt 2>&1
  echo "   [$W wisdom=$MRLANG_WISDOM: $*] whole card $(sort -n $O/smi | tail -1) MiB" >> $O/$T.txt; }

# 1. Right answers first, with the kernels in two kinds; stop if one fails.
lib split; ( cd src; MRLANG_LINES=1 flock ~/a40.lock timeout 900 python -m pytest -q -p no:cacheprovider \
  tests/test_frontend.py tests/test_encodings_priors.py --deselect src/tests/test_frontend.py::test_the_line_libraries_are_here ) \
  > $O/tests.txt 2>&1 || { echo 'tests failed' > $O/done.txt; exit 1; }

# 2. The rank 4 normal.  cuFFTDx beside it in the same run, first and last.
gap() { bench gap python src/tests/bench_lines.py --rank 4 --variants lines "$@"; }
for S in "192 192 192 --coils 4" "256 256 256 --coils 2"; do
  unset MRLANG_LINES_LIBRARY; W=cufftdx; gap --only $S; gap --only $S --budget 8G
  for V in one96 one64 split; do lib $V
    gap --only $S --tune threads=256               # the threads of before: registers alone
    gap --only $S; gap --only $S --budget 8G        # the threads by the new rule
    for T in 128 192 320 384 512; do gap --only $S --tune threads=$T; done
    gap --only $S --tune bare=1; gap --only $S --tune bare=2   # no transform; no table either
    MRLANG_WISDOM=$O/wisdom-$V.json gap --only $S   # the blocks found on this card
  done
  unset MRLANG_LINES_LIBRARY; W=cufftdx; gap --only $S
done
# Passes that load straight into registers, 512 as 8 8 8 and 384 as 6 8 8, as cuFFTDx.
lib straight; for S in "192 192 192 --coils 4" "256 256 256 --coils 2"; do
  for T in "" "--tune threads=256" "--tune threads=320" "--tune threads=512" "--budget 8G"; do gap --only $S $T; done
done
# 3. Lengths with a long odd factor and flat images: what the one kernel at 64 costs there.
export MRLANG_LINES=1
for V in one96 one64 split; do lib $V; bench flat python bench/line_lengths.py cuda
  bench flat python bench/line_lengths.py cuda volumes; done
echo done > $O/done.txt
