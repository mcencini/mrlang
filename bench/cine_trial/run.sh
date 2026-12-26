D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/S.so.xz > $D/S.so
export MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=$D/S.so
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
for P in 128 192 256 320 384 512; do flock ~/a40.lock timeout 600 python -u bench/cine_trial/run.py cine 20 $P 8 2>&1 | tail -1; done
flock ~/a40.lock timeout 600 python -u bench/cine_trial/check.py 2>&1
rm -r $D
