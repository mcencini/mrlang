# Gridded products with the transform by our own passes, against cuFFT with callbacks.
# Usage: run.sh CODE_FOLDER (which is only read: the libraries are links in a folder beside this)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$1/src; O=$HOME/mrlang-a40/runs/gridded-products; mkdir -p "$O"; rm -f "$O"/*.txt; cd "$1/src" || exit 1
K=$HERE/kernels; rm -rf "$K"; mkdir "$K"; ln -s "$1"/src/mrlang/_kernels/* "$K"/ && rm "$K/nufft_cuda.so" && ln -s "$HERE/nufft_cuda.so" "$K/nufft_cuda.so" || exit 1
export MRLANG_KERNELS=$K PYTHONPATH=$1/src:$1/src/tests
run() { echo "## $*" >> "$O/times.txt"; flock ~/a40.lock timeout 900 python -u "$@" >> "$O/times.txt" 2>> "$O/errors.txt" || echo "exit $? $*" >> "$O/times.txt"; }
run "$HERE/agree.py"
for C in "case=radial n=256" "case=radial n=192" "case=spirals n=256"; do
  run "$HERE/bench_nufft_stages.py" $C exact=0 ways=cufft,default,cufft,default
done
run "$HERE/bench_nufft_stages.py" case=radial n=256 ways=cufft,default
run "$HERE/bench_nufft_stages.py" case=plane exact=0 ways=cufft,default
echo done > "$O/done.txt"
