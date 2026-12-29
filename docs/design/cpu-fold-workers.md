# Worker count and workspace for the shifted normal

With four CPU workers, taking each pass across the volume reduced the
median time from **107.11 to 49.73 ms** in one process and **94.75 to
48.38 ms** in another. This doubled the declared workspace. With the
same limit as the unforced control, neither process showed a clear
repeatable improvement. The result concerns one development product,
the shifted 66×128×128 normal with eight coils.

## Results

[Raw records](data/cpu-fold-workers.jsonl) include the runnable names,
refusal strings and times. Plain is the unforced `_composed.composed`
handle before selection among operator implementations. We timed it
separately from the first listed name, combined / strips. The two
matched on parts, passes, estimated launches, moved bytes and work in
each process. Combined joins the middle reduction and expansion in
one fold. The other sequence keeps two separate picks. Each pair of
medians is in shuffle seed order 412, 913.

| Execution | One worker KiB | One worker ms | Four workers KiB | Four workers ms |
| --- | ---: | ---: | ---: | ---: |
| Plain | 2112 | 306.56, 262.19 | 4224 | 107.11, 94.75 |
| Combined / strips | 2112 | 326.53, 261.72 | 4224 | 101.97, 98.61 |
| Combined / folds | 8448 | 145.99, 138.10 | — | refused |
| Combined / parts | 16896 | 163.09, 153.36 | 67584 | 63.62, 64.88 |
| Combined / passes | 8448 | 182.83, 149.57 | 8448 | 49.73, 48.38 |
| Two picks / strips | 2816 | 162.32, 159.75 | 2816 | 102.87, 100.03 |
| Two picks / folds | 5632 | 154.60, 138.80 | 22528 | 68.05, 59.58 |
| Two picks / parts | 14080 | 165.78, 146.19 | 56320 | 66.14, 64.37 |
| Two picks / passes | 5632 | 155.91, 151.91 | 5632 | 51.26, 49.64 |

On one worker, combined / folds gave the lowest median both times,
with median paired ratios to plain of 0.526 and 0.551. That very name
was unavailable at four workers. The [earlier measurements](cpu-named-folds.md)
favored `parts` on one worker. The large gap to strips persists across
experiments, but the ranking among alternatives can change.

Both versions of `passes` beat the plain control in all 14 four-worker
rounds. For combined / passes the paired time ratios to plain had
medians of 0.523 and 0.521 with median absolute deviations of 0.029 and
0.063 respectively. Two picks / passes took about 3% longer by the
individual medians and used a third less workspace. The four-worker
results support testing the traversal first. They give little reason to
insist on a particular middle sequence.

## Workspace limits

Apply the limit to `work_bytes` before comparing medians. At the plain
control's own limit only combined / strips fits on one worker. On four
workers both strips fit. With a fixed 4,224 KiB budget across worker
counts, switching to two picks / strips helped only at one worker.
At 5,632 KiB, two picks / folds won at one worker and two picks / passes
won at four. Both took about half the plain time. A budget of 8,448 KiB
admitted the fastest named plan in every process. These are
filters on the same measurements. No allocation limit was imposed.
Declared workspace excludes the input, output, cached FFT buffers and
other process memory. Peak memory was not measured.

The change in availability for combined / folds follows the
`folds_in_turn` check in `runtime/cuda/lines/any.cu` at 772e5a5e. The
per-worker allowance is the larger of 2.5 times the core cache and
32 MiB divided by the smaller of the part and worker counts. With
eight parts and a 2 MiB core cache that gives 32 MiB on one worker and
8 MiB on four. Combined needs 8.25 MiB per worker, while two picks
needs 5.5 MiB. The latter remains available, with four copies of the
work array. The `passes` implementation shares its array across workers.

## Reproduction

Use the same [processor test build and runtime](cpu-named.md) as the
named CPU controls. Set `LIB` to the processor test library path. Keep
the FFT provider and core cache at their defaults. Each command runs
in a fresh process on a shared VM with a four-CPU quota. The earlier
[one-worker study](cpu-named-folds.md) omitted the plain control.

```sh
for n in 4 1; do
  for seed in 412 913; do
    OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n python -m bench.schedule_named_folds \
      split --threads "$n" --automatic --library "$LIB" --order-seed "$seed"
  done
done
python -m unittest bench.test_schedule_named_folds
```

All cases used the same complex64 inputs and the same mask with 1,408
acquired lattice points. The factors were [3, 2] and [2, 3]. Check
each named handle, its direct reconstruction and the plain control
against a full complex128 FFT reference, including addition to a
nonzero output. The maximum absolute error divided by the maximum absolute
reference value stayed below 2.31e-7 across all four processes.
After two warmup rounds, time overwrite into a common
output in seven shuffled rounds. Setup and image checks are outside
the timed calls. These measurements do not compare against listed
line kernels or establish a production speedup.
