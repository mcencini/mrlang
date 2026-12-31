# Fresh CPU development check of the four-worker traversal choice

## Protocol recorded before timing

Keep [#792's rule](cpu-worker-ties.md) unchanged. Consider the same
plan by parts instead of strips only with four parts on four workers
and no extra reported work bytes. The two products that motivated it
were small. Test transfer to the following deliberately constructed
families, selected after checking plan availability without timing.

- Use uncentered unitary FFT, a deterministic phase ramp varying over
  the last batch axis and inverse FFT. Test each spatial axis in turn
  on 6×18×20, 12×20×30, 32×36×40 and 40×54×60. These grids include
  extents outside the earlier development generator's size choices.
- Test both a single batch of four and two axes of two (24 products).
  Include a single batch of three as a control on every axis and size
  (12 products). Show the hypothetical result of removing the team
  guard for those controls. No timing-based exclusions or retuning.
- Run two fresh processes, pinned to CPUs 0–3. Reverse product order
  in the second process. Use the existing named CPU measurement with
  two warmups and eleven shuffled rounds, changing only the shuffle
  key by 1000 between recordings. Include the unforced control. Check
  every eligible name, its explicitly forced handle and the control for
  overwrite and addition against the complex128 factor chain at 2e-5.
- Compare each switched median with first-listed strips and separately
  with the unforced median. Count ratios over 1.05, including repeated
  regressions on the same product. Report coverage within 5% of the
  fastest named median before and after the rule, and median ratios
  by axis and spatial size. A repeatable regression beyond 5% disproves
  a general safe-switch claim. No new threshold will be fit here.

This is CPU development work only. It reads no campaign cases or timings.

## Results

The four-worker match **does not guarantee a safe switch**. Across
36 products, coverage within 5% of the fastest named median improved
from 10 to 18 in run 0 and from 12 to 18 in run 1. Yet three of the
24 switched products lost more than 5% against strips in **both**
processes. All three transform the innermost axis. Against the separate
unforced control, no four-part loss over 5% repeated on the same product.

Each cell below gives parts / first-listed strips and parts / unforced,
in that order. Take the median of 11 times for each handle, then the
ratio, then the median across products in a group. Values below one
favor parts. The three-part row is a hypothetical switch with only
the team guard removed.

| Group | Products | Run 0 | Run 1 |
|---|---:|---:|---:|
| Four parts | 24 | 0.912 / 0.968 | 0.955 / 0.929 |
| Outer spatial axis | 8 | 0.956 / 0.906 | 0.891 / 0.929 |
| Middle | 8 | 0.843 / 0.958 | 0.937 / 0.791 |
| Inner | 8 | 0.935 / 0.973 | 1.074 / 0.991 |
| 6×18×20 | 6 | 0.731 / 0.732 | 0.773 / 0.719 |
| 12×20×30 | 6 | 0.772 / 0.958 | 0.854 / 0.891 |
| 32×36×40 | 6 | 1.039 / 1.003 | 1.045 / 0.982 |
| 40×54×60 | 6 | 1.021 / 0.985 | 1.052 / 0.995 |
| Three parts | 12 | 1.022 / 1.049 | 1.143 / 1.118 |

| Four-part losses repeated against strips | Shape | Run 0 | Run 1 |
|---|---|---:|---:|
| 79224 | 4×32×36×40 | 1.058 / 1.181 | 1.072 / 0.827 |
| 79225 | 2×2×32×36×40 | 1.162 / 0.990 | 1.612 / 2.091 |
| 79234 | 2×2×40×54×60 | 1.076 / 0.975 | 1.077 / 1.065 |

Four-part regressions over 5% numbered 7 / 5 in run 0 and 9 / 4 in
run 1, using the same two baselines. Removing the team guard adds
5 / 6 and 8 / 7 such regressions, with 4 / 5 repeated across processes.
Retain that guard in further experiments. For four parts, multiplying
the sum of strips minus parts medians by 40 gives +8.95 ms then
−39.31 ms. Product 79225 alone contributes −52.80 ms in run 1.
This arithmetic projection excludes setup. A favorable median across
products need not save time across repeated workloads.

These deliberately chosen examples test transfer to one family.
The smaller grids look promising, but two processes on a shared host
cannot identify a stable cutoff. The cgroup had four CPUs of quota,
and its throttle counter increased by 105 and 70 periods during the
two captures. That includes setup and other processes. No timings
were excluded. Neither a timing mechanism nor a production dispatch
change follows from this observation. Work bytes are reported by the
plan and do not establish peak memory.

## Reproduction

[The protocol and capture code](https://github.com/mcencini/mrlang/commit/97b5c215a2a419f07f1e875f806af27c404a9fcd)
were committed before timing on base 1015ac2c. Each
[forward](data/cpu-worker-transfer-0.jsonl) and
[reverse](data/cpu-worker-transfer-1.jsonl) recording contains
285 eligible names including thin strips, plus 36 unforced controls.
Maximum relative image error was 2.315e-6 (rounded up). Each record
includes the content hashes of the existing native build used on
Xeon Platinum 8573C with torch 2.16.0+cpu and torch FFT. Run
`python -m bench.schedule_worker_transfer` to replay both files offline.
For fresh measurements set MRLANG_KERNELS to a matching CPU build and
run from the repository root.

```sh
export PYTHONPATH=$PWD/src:$PWD/src/tests:$PWD
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_DYNAMIC=FALSE
export MRLANG_JIT=0 MRLANG_WISDOM=0 CUDA_VISIBLE_DEVICES=''
for repeat in 0 1; do
    taskset -c 0-3 python -m bench.schedule_worker_transfer \
        --library "$MRLANG_KERNELS/lines_cpu_x86-64-v4.so" \
        --repeat "$repeat" > "/tmp/transfer-$repeat.jsonl"
done
python - <<'PY'
import json
from bench.schedule_worker_transfer import study
with open("/tmp/transfer-0.jsonl") as a, open("/tmp/transfer-1.jsonl") as b:
    print(study(map(json.loads, a), map(json.loads, b)))
PY
```
