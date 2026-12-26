D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/S.so.xz > $D/S.so
export MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=$D/S.so
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
run() { flock ~/a40.lock timeout 600 python -u bench/cine_trial/own.py $1 $2 2>&1 | grep -v "^ \|Traceback" | tail -2; [ -n "$3" ] || return 0; flock ~/a40.lock timeout 600 python -u bench/cine_trial/run.py cine 20 $2 8 2>&1 | tail -1; }
both() { for l in 1 3; do echo "== $2, $3 places, $4 a thread, level $l"; SERIES_T=$3 SERIES_HELD=$4 SERIES_LEVEL=$l run $1 $2 cine; done; }
for c in "256 128" "192 192" "256 256" "64 320" "96 384" "32 512"; do set -- $c; for t in 4 8 16; do echo "== $2, sum in shared memory, $t places"; SERIES_T=$t SERIES_ARRAYS=1 run $1 $2; done; done
both 256 128 8 4; both 256 128 16 8; both 192 192 8 6; both 192 192 16 12; both 256 256 8 8; both 256 256 16 16
both 64 320 8 10; both 64 320 4 10; both 96 384 8 12; both 96 384 16 16; both 32 512 8 16; both 32 512 4 8
rm -r $D
