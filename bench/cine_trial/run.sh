# One command per lock.  From the folder of the code; results on stdout.
D=$(mktemp -d ${TMPDIR:-$HOME/mrlang-a40/tmp}/cine.XXXX); for v in A B; do xz -dc bench/cine_trial/$v.so.xz > $D/$v.so; done
export MRLANG_WISDOM=0
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
go() { flock ~/a40.lock timeout 600 python -u bench/plane_in_cache/generated.py "$@" 2>&1 | tail -${N:-1}; }
for v in A B; do export MRLANG_LINES_LIBRARY=$D/$v.so
  for t in 192 256 288 384 512 768; do echo "== $v (B: loads ahead), $t threads"; export THREADS=$t
    go cine 20 384 8; go slices 64 384 8; go cine 20 320 8; go slices 256 128 8
    [ $v = A ] && { go cine 20 256 8; go cine 20 192 8; }
    [ $t = 256 -o $t = 384 ] && { N=8 TRIAL=64 go cine 20 384 8; TRIAL=5 go cine 20 384 8; TRIAL=13 go cine 20 384 8; }
  done
done
rm -r $D
