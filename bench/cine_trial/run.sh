# One command per lock.  From the folder of the code; results on stdout.
D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/S.so.xz > $D/S.so
export MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=$D/S.so
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
go() { flock ~/a40.lock timeout 600 python -u bench/cine_trial/run.py "$@" 2>&1 | grep -v "^ \|Traceback" | tail -2; }
echo "== reference: 4 places, 1 array"; SERIES_T=4 SERIES_ARRAYS=1 go cine 20 384 8
# size, places of the readout, places a thread
for c in "384 4 6" "384 4 4" "384 4 8" "384 8 12" "384 8 8" "128 8 4" "128 8 8" "128 16 8" "192 8 6" "192 8 8" "192 16 12" "256 8 8" "256 4 4" "256 16 8" "320 4 5" "320 8 8" "320 8 5" "512 4 8" "512 4 4" "512 2 4"; do set -- $c
  for l in 1 2 3; do echo "== $1, $2 places, $3 a thread, level $l"; SERIES_T=$2 SERIES_HELD=$3 SERIES_LEVEL=$l go cine 20 $1 8; done; done
rm -r $D
