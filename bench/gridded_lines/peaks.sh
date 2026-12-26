# The peaks and times of gridded products with one array for the rows of the basis, and before.  Usage: peaks.sh CODE_FOLDER   (after run.sh, whose folder of links it uses)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd)
export MRLANG_KERNELS=$HERE/kernels PYTHONPATH=$1/src:$1/src/tests
N=$HERE/new; rm -rf "$N"; mkdir -p "$N/mrlang"; ln -s "$1"/src/mrlang/* "$N/mrlang/" && rm "$N/mrlang/_nufft.py" && cp "$HERE/_nufft.py" "$N/mrlang/_nufft.py" || exit 1
for SRC in "$1/src" "$N"; do
  echo "## $SRC"
  export PYTHONPATH=$SRC:$1/src/tests; cd "$HERE"
  flock ~/a40.lock timeout 300 python -u -c "import mrlang._nufft as n; print(n.__file__)"
  flock ~/a40.lock timeout 300 python -u "$HERE/peaks.py"
  flock ~/a40.lock timeout 600 python -u "$HERE/bench_nufft_stages.py" case=spirals n=256 exact=0 ways=default
done
