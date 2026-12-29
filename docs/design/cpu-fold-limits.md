# Workspace on two CPU normals

For explicit partial Fourier at 48×96×96, four workers need **1,152 KiB**
of declared workspace among these plans to come within 5% of the fastest in
both runs. The unforced handle already uses that amount. At 864 KiB
only the two full-volume `passes` variants fit, and both were slower.
For the explicit 3×2 control at 66×128×128 the combined fold declares
zero workspace. Neither case shows the large, repeatable benefit of
changing traversal seen on the [shifted grid](cpu-fold-workers.md).

[All eight processes](data/cpu-fold-limits.jsonl) used eight coils and
the CPU implementation at 83757ef8. **Plain** is a separately timed,
unnamed `_composed.composed` handle. This measures the general passes
before any choice among operator implementations. The first named
handle matches its reported metadata on each product. Pairs of times
are medians in shuffle seed order 412 and 913.

## Partial Fourier

The mask acquires 864 lattice points and retains the first three
quarters of the second axis. Both directions fold by four. Round uses
a single `round1` pass between the two picks. The two-line sequence separates the
forward and reverse transforms.

| Execution | One worker KiB | One worker ms | Four workers KiB | Four workers ms |
| --- | ---: | ---: | ---: | ---: |
| Plain | 288 | 25.61, 26.30 | 1152 | 15.05, 10.07 |
| Round / strips | 288 | 26.58, 27.68 | 1152 | 16.60, 10.22 |
| Round / slabs | 288 | 25.41, 25.69 | 1152 | 16.10, 9.77 |
| Round / folds | 864 | 45.62, 44.16 | 3456 | 52.07, 22.79 |
| Round / parts | 4320 | 43.00, 41.03 | 17280 | 47.92, 23.55 |
| Round / passes | 864 | 42.51, 42.77 | 864 | 48.84, 16.52 |
| Two lines / strips | 288 | 26.80, 26.05 | 1152 | 15.98, 10.45 |
| Two lines / folds | 864 | 44.60, 41.49 | 3456 | 54.55, 23.20 |
| Two lines / parts | 4320 | 44.75, 48.58 | 17280 | 54.37, 23.76 |
| Two lines / passes | 864 | 42.83, 43.52 | 864 | 49.75, 17.57 |

On one worker, slabs had the lowest named median both times. Against
plain the median paired ratios were 1.005 and 0.961 with median absolute
deviations of 0.076 and 0.022. On four workers those ratios were 1.053
and 0.971 with deviations of 0.075 and 0.054. The small differences
change direction. Compare within each process, especially since the
four-worker plain median varied from 15.05 to 10.07 ms.

The lower workspace limit changes which traversals fit. In
`runtime/cuda/lines/any.cu`, `Any::takes` counts one strip or slab per
worker. For this mask each holds 288 KiB, so four together cost 1,152
KiB. The full-volume `passes` traversal shares its 864 KiB between
workers. This saves 25% with four workers, but the paired median times
for round / passes were 3.196 and 1.628 times plain. With one worker
the workspace ordering reverses. A single strip or slab needs just a
third of the shared array.

## Regular 3×2 control

This mask starts at zero on both axes. It acquires 1,408 lattice points
and lowers to one factor of six in each direction. The shifted product
has the same count and uses a different operator.

| Execution | One worker KiB | One worker ms | Four workers KiB | Four workers ms |
| --- | ---: | ---: | ---: | ---: |
| Plain | 0 | 47.22, 48.61 | 0 | 28.32, 25.86 |
| Combined / passes | 0 | 49.29, 50.05 | 0 | 26.81, 27.77 |
| Two picks / strips | 512 | 54.68, 53.63 | 2048 | 33.63, 29.13 |
| Two picks / folds | 1408 | 89.76, 89.62 | 5632 | 68.03, 50.12 |
| Two picks / parts | 9856 | 92.80, 89.76 | 39424 | 62.21, 55.72 |
| Two picks / passes | 1408 | 90.35, 97.54 | 1408 | 50.49, 48.53 |

The combined fold had the lowest named median in all four processes.
Splitting it into two picks introduced a work array even when using
strips, the fastest split traversal. The benefit of replacing strips
on the shifted product does not carry over to this control.

## Reproduction and limits

Set `WAY` to the source checkout and `MRLANG_KERNELS` to the CPU runtime
directory. Use the [processor test helper](cpu-named.md) with Python sources and
`any` from 83757ef8. The earlier #439 test library lacks the counts
symbol expected by this Python interface. The runs used GCC 14 at -O2,
the CPU runtime from 4b62956a, torch 2.16.0+cpu, oneMKL, complex64 and
a shared virtual Xeon Platinum 8573C with a four-CPU quota. Four-worker
processes used the default affinity. One-worker processes ran on CPU 4
and could overlap other single-worker jobs on separate CPUs.

```sh
export PYTHONPATH="$WAY/src:$WAY/src/tests" MRLANG_JIT=0 MRLANG_WISDOM=0
export MRLANG_SHORT=1 MRLANG_LINES_CPU=1 OPENBLAS_NUM_THREADS=1
export OUT=$(mktemp -d)
python -c 'from pathlib import Path; import os, card_on_host; card_on_host.for_processor(Path(os.environ["OUT"]), "any")'
for n in 4 1; do
  prefix=()
  if [ "$n" = 1 ]; then prefix=(taskset -c 4); fi
  export OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n
  for key in pf48 together; do
    for seed in 412 913; do
      "${prefix[@]}" python -m bench.schedule_named_folds "$key" --threads "$n" \
        --automatic --library "$OUT/lines_cpu.so" --order-seed "$seed"
    done
  done
done
python -m unittest bench.test_schedule_named_folds
```

The benchmark checks the plain, listed and directly reconstructed
handles against a full complex128 FFT reference, including addition to
nonzero output. The largest absolute error divided by the maximum
absolute reference value stayed below 1.86e-7. The benchmark times overwrite in seven shuffled rounds after two
warmups. Limits filter declared work arrays offline. No memory cap
was imposed and no peak measured. A zero work array does not account
for inputs, outputs, tables, stack space or runtime buffers.
