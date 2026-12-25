# The transform alone on the A40.  Usage: run.sh FOLDER   (alone.py and the three unpacked libraries)
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; cd "$1" || exit 1
O=$HOME/mrlang-a40/runs/transform-alone; mkdir -p "$O"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,memory.used --format=csv -l 5 > "$O/clocks.csv" & W=$!
flock ~/a40.lock timeout 1800 python -u alone.py ./alone.so ./nowaits.so ./bitwise.so > "$O/alone.jsonl" 2> "$O/alone.err"
echo "exit $?" > "$O/done.txt"; kill $W
