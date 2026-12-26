# One command per lock.  From the folder of the code; results on stdout.
D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/S.so.xz > $D/S.so
export MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=$D/S.so
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
go() { flock ~/a40.lock timeout 600 python -u bench/cine_trial/run.py "$@" 2>&1 | tail -1; }
echo "== as before"; MRLANG_SHORT=0 go cine 20 384 8
echo "== chosen"; go cine 20 384 8; go cine 20 384 8
for t in 128 192 256 384 512; do for l in "2 1" "2 2" "4 1" "4 2" "3 2" "6 1"; do set -- $l
  export SERIES_THREADS=$t SERIES_T=$1 SERIES_ARRAYS=$2; echo "== threads $t, $1 places, $2 arrays"; go cine 20 384 8; done; done
unset SERIES_THREADS SERIES_T SERIES_ARRAYS
for P in 128 192 256 320 384 512; do for l in "2 2" "4 1" "4 2" "8 1" "8 2" "16 1"; do set -- $l
  case "$P $l" in "384 8 1"|"384 8 2"|"256 8 2"|"384 16 1"|"320 16 1"|"320 8 2"|"256 16 1"|"512 8 1"|"512 8 2"|"512 16 1"|"512 4 2") continue;; esac
  export SERIES_T=$1 SERIES_ARRAYS=$2; echo "== $P, $1 places, $2 arrays"; go cine 20 $P 8; done; done
unset SERIES_T SERIES_ARRAYS
for f in 1 4 20 100 400; do go cine $f 256 8; done; go cine 20 256 32
rm -r $D
