#!/bin/bash
# copies.sh: copies of small frames in host memory by number of threads.  Lies in epi41/bench/trial.
NEW=$(cd "$(dirname "$0")/../.." && pwd)
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
for f in ~/mrlang-a40/epi40/src/mrlang/_kernels/*; do
  n=$(basename "$f"); mkdir -p "$NEW/src/mrlang/_kernels"
  [ -e "$NEW/src/mrlang/_kernels/$n" ] || ln -s "$(readlink -f "$f")" "$NEW/src/mrlang/_kernels/$n"
done
ln -sfn "$NEW/bench/trial/copies-call_cpu_x86-64-v4.so" "$NEW/src/mrlang/_kernels/call_cpu_x86-64-v4.so"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$NEW/src
cd "$NEW" && cat COMMIT
python -c "import torch; print(torch.get_num_threads(), 'threads')"
for mb in 1.6 1.6 0.4 12; do echo "# $mb MB"; flock ~/a40.lock timeout 100 python -u bench/host_copies.py --megabytes $mb 2>&1 | tail -n 14; done
echo "# done"
