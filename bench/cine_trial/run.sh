# One command per lock.  From the folder of the code; results on stdout.
D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); xz -dc bench/cine_trial/lines_cuda.so.xz > $D/lines_cuda.so
export MRLANG_LINES_LIBRARY=$D/lines_cuda.so MRLANG_WISDOM=0
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
go() { flock ~/a40.lock timeout 600 python -u bench/plane_in_cache/generated.py "$@" 2>&1 | tail -${N:-1}; }
echo "== shipped library"; (unset MRLANG_LINES_LIBRARY; go cine 20 384 8)
echo "== clocks"; N=8 TRIAL=64 go cine 20 384 8; N=8 TRIAL=64 SLICES=1 go cine 20 384 8; N=8 TRIAL=64 go cine 20 256 8; N=8 TRIAL=64 go cine 20 192 8
for t in 0 1 2 4 8 5 9 12 13; do echo "== trial $t"; TRIAL=$t go cine 20 384 8; done
echo "== one frame at a time"; SLICES=1 go cine 20 384 8; SLICES=1 TRIAL=1 go cine 20 384 8
for c in 8 6 4; do echo "== columns $c"; COLUMNS=$c go cine 20 384 8; done
for i in 2 4 8 40; do echo "== frames $i"; go cine $i 384 8; done
rm -r $D
