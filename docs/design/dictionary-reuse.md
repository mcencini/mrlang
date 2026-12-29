# How many matches repay cone preparation? (#254 M1)

The [earlier comparison](dictionary-cones.md) estimated the crossover by
adding separate first-call and warm medians. Here each clock starts before
constructing a dictionary and runs through 24 consecutive calls on **different
batches**. On real decays the median cumulative time for native cones stayed
below grouped exhaustive FP32 from call 5, earlier than the estimated 13.
Real cluster results varied from a lead on the very first call to no sustained
lead through 24. A fixed reuse threshold would be unreliable.

## Cumulative milliseconds, default cones / grouped FP32

Take the median of six traces separately for each method and call count.
The crossover is the first call from which the default stays strictly faster
through the final call. The last column applies that same criterion to each
individual pair in run order. A dash means no sustained lead within the
measured horizon. A lead beginning at call 24 has only one observation.

| Atoms | Call 1 | Call 8 | Call 24 | Crossover | Six paired crossovers |
|---|---:|---:|---:|---:|---|
| Real random | 59.3 / 18.4 | 172.8 / 69.7 | 400.5 / 175.5 | — | —, —, —, —, —, — |
| Real decay | 43.7 / 20.4 | 61.7 / 87.0 | 98.8 / 231.4 | 5 | 5, 7, 4, 2, 6, 8 |
| Real cluster | 60.5 / 17.2 | 97.0 / 86.5 | 168.4 / 237.5 | 15 | 5, 1, 18, 24, —, 9 |
| Complex random | 210.2 / 42.2 | 651.0 / 172.8 | 1500.2 / 602.7 | — | —, —, —, —, —, — |
| Complex decay | 138.0 / 68.6 | 186.1 / 223.2 | 276.8 / 642.9 | 5 | 8, 11, 5, 2, 7, 1 |
| Complex cluster | 187.1 / 56.6 | 276.6 / 227.7 | 450.5 / 591.6 | 14 | 10, 7, 11, 12, 20, — |

By call 24 cones were ahead on all 12 decay pairs and 10 of 12 cluster
pairs. Grouped FP32 was ahead on all 12 random pairs. This measures a
particular synthetic workload on a shared VM. Scheduling and preparation
costs vary, and the inputs also change between calls. The experiment cannot
separate those effects or establish a production switching rule.

## Reproduction

[Driver](../../bench/dictionary_reuse.py) and [raw traces](data/dictionary-reuse.jsonl).
Reuse the 16,384 × 32 real and complex dictionaries. Each call processes
256 signals drawn with the call number as the seed, using the same noise
settings as the previous benchmark. Both paths see identical inputs.
One priming call per path precedes six fresh paired sequences, alternating
which goes first. Timers include construction, layout preparation, every
match and retaining the outputs. Input generation, helper compilation,
garbage collection before each sequence and validation are outside.

The driver verifies the native cone flag and checks every label and scale
against separately forced native exhaustive matching. All labels agreed
across the 36,864 distinct input positions. The largest absolute scale
difference was below 9.54e-7. The grouped helper uses the original FP32
atoms throughout. Neither path quantizes the table.

The first two commands only require Python. Regeneration on c6178834 used
the CPU formula module, PyTorch 2.16.0+cpu, GCC 14.2.0 and one thread pinned
to CPU 3 on the Xeon Platinum 8573C VM.

```sh
python -m bench.dictionary_reuse --report docs/design/data/dictionary-reuse.jsonl
python -m unittest bench.test_dictionary_reuse
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_reuse
```
