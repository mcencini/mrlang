D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/S.so.xz > $D/S.so
export MRLANG_WISDOM=0 MRLANG_LINES_LIBRARY=$D/S.so
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
flock ~/a40.lock timeout 600 python -u bench/cine_trial/own.py 96 128 160 192 224 256 288 320 384 448 512 640 1024 2>&1
flock ~/a40.lock timeout 600 python -u bench/cine_trial/check.py 2>&1
rm -r $D
