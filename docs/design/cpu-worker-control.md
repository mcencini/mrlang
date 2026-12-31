# Do worker binding and passive waits stabilize CPU trials?

**Neither intervention made the median pick more repeatable.** On
62 development products the winner changed between processes on 20
products sharing a CPU mask, 22 with individual binding and 24 with
binding plus passive waiting. Passive waiting more than doubled the
median time spent in the nine trial calls. Keep the wait policy and
binding visible when comparing runs.

## What ran

The Linux runtime's `_attach_thread_pool` takes `GOMP_parallel` and
the OpenMP thread queries from PyTorch's GNU OpenMP library. PyTorch
reported the OpenMP parallel backend and oneMKL. The probe verified
runtime attachment and exactly one mapped `libgomp.so.1`. A four-member
parallel region identified the team's native thread IDs before and
after each sweep. Inspecting all process threads instead would include
other threads with different masks.

Each process ran under `taskset -c 0-3` on a shared virtual Xeon
Platinum 8573C with a quota of four CPUs. OpenMP and MKL requested four
threads with dynamic OpenMP teams disabled. The probe checked each team
member's Linux affinity at both endpoints.

- **Shared** allowed every member to use CPUs 0–3.
- **Bound** used close binding to four explicit single-CPU places.
- **Passive** added `OMP_WAIT_POLICY=PASSIVE` to bound. The other
  conditions left the wait policy unset.

Use the [same trial design](cpu-trial-order.md), including two warmups
and the shuffled order of retained names. Each trial selects on only
the isolated block of three names and three rounds. Evaluate against
all 319 runnable names across the products in the **other process
under the same configuration**, eleven rounds per name. The same seeds,
shortlists, metadata and build were verified across conditions. The
maximum relative image error against the complex128 factor chain was
below 1.13e-6.

## Selection

Paired cells show trial process 0 evaluated on 1, then 1 evaluated
on 0. Within counts products at most 5% slower than the fastest
evaluation median. Harms count picks over 5% slower than the first
named plan. Worst is maximum loss versus fastest. Agreement requires
the raw median and guarded paired ratio rules to agree before switching.

| Configuration | Rule | Changed | Within | Harms | Worst |
| --- | --- | ---: | ---: | ---: | ---: |
| Shared | Median | 20 | 52, 43 | 4, 10 | 607.0%, 98.9% |
| Shared | Agreement | 17 | 49, 44 | 2, 4 | 67.4%, 67.9% |
| Bound | Median | 22 | 39, 41 | 7, 11 | 92.5%, 95.5% |
| Bound | Agreement | 16 | 42, 44 | 1, 5 | 92.5%, 95.5% |
| Passive | Median | 24 | 40, 41 | 12, 13 | 102.0%, 117.2% |
| Passive | Agreement | 17 | 41, 45 | 5, 6 | 54.7%, 33.5% |

The shared outlier was seed 43201. The switch to separate line passes
won the trials by less than a microsecond (109.168 versus 110.080 µs).
In process 1 its median was 792.211 versus 112.051 µs. Its evaluation
samples ranged from 105 µs to 3.80 ms. Agreement vetoed the switch.
The extreme loss is sensitive to one unstable comparison.

## Scheduling observations

Pairs here refer to each process's own samples in order 0, 1. Trial
time is the median sum of nine timed calls. Baseline is the median of
the first name's evaluation medians across products. Scatter is the
median across products of that name's median absolute deviation divided
by its own median.

| Configuration | Trial ms | Baseline µs | Scatter | Voluntary switches | Involuntary switches | Process CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 0.740, 0.973 | 55.7, 60.3 | 11.6%, 12.8% | 9633, 9683 | 63, 67 | 6.30, 9.90 |
| Bound | 0.828, 0.675 | 50.6, 52.2 | 13.1%, 8.1% | 8883, 8356 | 131, 41 | 6.48, 5.94 |
| Passive | 2.003, 2.121 | 127.8, 126.2 | 11.7%, 8.2% | 95789, 96149 | 16, 9 | 4.62, 4.50 |

Switches sum Linux scheduler deltas across the four team members.
No team member recorded a migration, even with a shared mask. Passive
waiting used less process CPU time and incurred many more voluntary
switches. Counters span the full sweep including planning, checks and
both trial blocks. Cgroup throttling deltas ranged from 0 to 35.7 ms
and include other processes. The guest exposed no CPU frequency controls.
Host scheduling and clock variation remain possible. Two processes per
configuration cannot separate these effects or explain individual calls.

## Reproduction

Run `python -m bench.schedule_worker_control` for the six archived
`docs/design/data/cpu-worker-control-*.jsonl` files. Each starts with
the process counters and masks. Run `python -m unittest bench.test_schedule_worker_control`
for offline checks. To capture new records, use the same Linux
[83757ef8 build and environment](cpu-fold-limits.md) in this order.

```sh
for pair in shared-0 bound-0 passive-0 passive-1 bound-1 shared-1; do
  taskset -c 0-3 python -m bench.schedule_worker_control \
    --library "$OUT/lines_cpu.so" --mode "${pair%-*}" --repeat "${pair#*-}" \
    > "$OUT/cpu-worker-control-$pair.jsonl"
done
```
