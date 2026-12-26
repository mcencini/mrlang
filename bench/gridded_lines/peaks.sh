# The peaks of gridded products once more, both orders.  Usage: peaks.sh CODE_FOLDER   (after run.sh, whose folder of links it uses)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; HERE=$(cd "$(dirname "$0")" && pwd); cd "$1/src" || exit 1
export MRLANG_KERNELS=$HERE/kernels PYTHONPATH=$1/src:$1/src/tests
flock ~/a40.lock timeout 300 python -u "$HERE/peaks.py"
