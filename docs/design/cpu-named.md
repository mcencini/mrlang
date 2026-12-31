# Named CPU execution and the plain control

The [ranking experiment](cpu-way-score.md) asks which **named** execution
to select. Here we separately time the unforced `_composed.composed`
handle. This is the general-pass default, before any choice between
operator implementations. The first entry in the enumeration is a
prediction of that default. The two need separate measurements.

## Development experiment

For each of 128 phase and matrix-row products, make every eligible
named handle and request it again directly by name. Check matching
counts, work and traffic. Check both handles and the plain control
against the complex128 factor chain for overwrite and addition to
nonzero output. Every check passed the 2e-5 relative maximum error
limit. Refusal strings stay in `refused`, outside the runnable candidates.
The API returns a reason string without a classification, so we cannot
infer which refusals are due to missing code or budgets.

Time the listed handles and plain control in shuffled rounds with two
warmups and eleven measurements. The two processes per worker count
change shuffle seeds by 1000. Timing includes Python dispatch and native
execution into the same output buffer. Setup, validation, allocation of
the output and the search itself are excluded. The paired measurements
share process state and scratch buffers. There is no peak-memory claim.

| Workers | Runnable / refused per run | Plain within 5% of fastest named | p95 loss | Worst loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 528 / 1,478 | 103 then 105 of 128 | 16.79%, 31.57% | 41.37%, 50.27% |
| 4 | 475 / 1,531 | 79 then 82 of 128 | 53.95%, 59.01% | 235.86%, 199.51% |

Loss divides the plain median by the best named median and subtracts
one. It can be negative. Even equivalent handles are timed separately
and taking a minimum favors the named set in noise. These short calls
on a shared virtual machine show considerable scatter. A single extreme
ratio does not establish a dispatch error.

On one worker, seeds 43249 and 43303 gave three grouped passes in the
plain handle but one in the first named handle. Both had three parts,
three passes and zero work. In 772e5a5e, `Any::settle(RULES)` tries
`in_strips()`, which can split groups even when no strip is taken.
Reconstructing `PASSES` skips that step. The CPU `launches` field counts
passes of group leaders. It is not a hardware counter. No metadata
mismatch occurred with four workers. Equal metadata alone cannot
establish identical dispatch.

## Changing the worker count

Take the minimum-median name at one worker and look it up at four.
Nine winners were unavailable in each run. Of the 119 that remained,
76 were within 5% in each run. The p95 losses among available names
were 83.75% and 71.74%. In reverse, 95 of 128 then 100 of 127 available
names were within 5%. One was unavailable in the second run. Keep the
worker count in the cache key and recheck legality before reuse.
This comparison includes timing noise and different CPU affinity.

See also the [folded products](cpu-named-folds.md) and the [single
boundary experiment](cpu-staging.md). The latter uses an earlier CPU
build and measures a different choice of grouping.

## Reproduction

Run `python -m bench.schedule_way_controls` on the committed development
files. For fresh draws, use Python sources and the processor test build
of `any` from 772e5a5e. The archived runs used the CPU runtime of
4b62956a, Xeon Platinum 8573C, GCC 14 at -O2, torch 2.16.0+cpu, torch
FFT and complex64. Each record includes library hashes. The VM had a
four-CPU quota. Single-worker runs could overlap another one-worker
experiment. The commands below assume the benchmark checkout is current,
the producer checkout is in WAY and the CPU runtime directory is in
MRLANG_KERNELS.

```sh
export PYTHONPATH="$WAY/src:$WAY/src/tests" MRLANG_JIT=0 MRLANG_WISDOM=0
export MRLANG_SHORT=1 OPENBLAS_NUM_THREADS=1
export OUT=$(mktemp -d)
python -c 'from pathlib import Path; import os, card_on_host; card_on_host.for_processor(Path(os.environ["OUT"]), "any")'
for n in 1 4; do
  cpus=4
  if [ "$n" = 4 ]; then cpus=0-3; fi
  export MKL_NUM_THREADS=$n OMP_NUM_THREADS=$n
  for offset in 0 1000; do
    taskset -c "$cpus" python -m bench.schedule_named "$OUT/lines_cpu.so" \
      --threads "$n" --offset "$offset" > "$OUT/$n-$offset.jsonl"
  done
done
```
