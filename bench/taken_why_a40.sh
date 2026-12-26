# Usage: taken_why_a40.sh CODE_FOLDER (only read), from the folder that holds bench/
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH=$1/src:$HERE/bench:$HERE/src/tests PYTHONDONTWRITEBYTECODE=1; cd "$HERE" || exit 1
O=$HOME/mrlang-a40/runs/taken-why; mkdir -p "$O"; rm -f "$O"/*.txt
run() { flock ~/a40.lock timeout 900 python -u bench/taken_why.py "$@" >> "$O/found.txt" 2>> "$O/errors.txt" || echo "exit $? $*" >> "$O/found.txt"; }
for L in 0 8; do echo "## why $L" >> "$O/found.txt"; run why $L; done
for TURN in 1 2; do for GROW in False True; do
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:$GROW PYTORCH_ALLOC_CONF=expandable_segments:$GROW
  echo "## expandable_segments:$GROW" >> "$O/found.txt"
  for C in train-unet-lines-96x96x96-c6-r4 cg-radial-192x192x192-c6-r4-k24-in1G fista-llr-lines-192x192x192-c8-r4-k24 cg-lines-256x256x256-c8 fit-bloch-radial-64x64x64-c8; do run time $C 0; done
  run time train-unet-lines-160x160x160-c6-r4 8
done; done
echo done > "$O/done.txt"
