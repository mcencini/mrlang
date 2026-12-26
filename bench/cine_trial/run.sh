# One command per lock.  From the folder of the code; results on stdout.
D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); for v in A D; do xz -dc bench/cine_trial/$v.so.xz > $D/$v.so; done
export MRLANG_WISDOM=0
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
go() { flock ~/a40.lock timeout 600 python -u bench/plane_in_cache/generated.py "$@" 2>&1 | tail -${N:-1}; }
for v in A D; do export MRLANG_LINES_LIBRARY=$D/$v.so
  for c in 6 7; do echo "== $v (D: a number a line), columns $c"; export COLUMNS=$c
    N=8 TRIAL=64 go cine 20 384 8; go cine 20 384 8; go cine 20 384 8; go cine 21 384 8; SLICES=2 go cine 20 384 8
  done
done
for P in 128 160 192 224 256 288 320 352 400 416 448 512; do for c in 8 7 6 5 4; do export COLUMNS=$c; echo "== D columns $c"; go cine 20 $P 8; done; done
export MRLANG_LINES_LIBRARY=$D/A.so
for P in 192 256 320; do export COLUMNS=8; echo "== A columns 8"; go cine 20 $P 8; done
rm -r $D
