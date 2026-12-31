# Does the launch score predict time or pick a plan?

On 88 matched A40 development routes the median error factor was **1.118**,
the nearest-rank 80th percentile **1.203** and the worst **1.469**. Each
factor is the larger of measured / predicted and its reciprocal. The
largest miss was the 192 adjoint of the 3% matrix shot with a slab of 32,
0.954 ms predicted against 1.402 ms measured.

These observations test absolute cost. The archived table has one
passes time per product and direction, with no forced execution IDs.
For example, at 256 the normal of the 25% matrix shot with a slab of 32
has an estimate of 18.90 ms against 22.14 ms measured. A different
sequence costs 14.18 ms by the formula. Its speedup is still a prediction.

## Replaying the development tables

Use the same revision and groups files as the [launch audit](schedule-launches.md).

```sh
folder=$(mktemp -d)
for n in 192 256
do
    git show "7f440321:bench/schedule_data/groups-$n.jsonl" > "$folder/groups-$n.jsonl"
done
python -m bench.schedule_card_replay "$folder"
python -m bench.schedule_score_transfer docs/design/data/cpu-pass-predictions.json
```

The [signatures](data/a40-plan-counts.jsonl) transcribe parts, passes,
launches excluding clears and moved bytes from `plans.txt` at that revision.
Use the regular stand-in where applicable. Three routes use planes in
the launch trace, the middle readout normal at both sizes and the 256
plane normal. Use ordinary launches elsewhere. Match one chosen plan
across the given and shortened forms by all four counts before looking
at times. Both first-readout normals remain ambiguous. Of 112 rows, 22
lack a passes comparison and 90 have one. This identification relies on
the archived plan counts and cannot check numerical agreement or prove
identity across builds.

The [predictions](data/a40-predictions.jsonl) use the native headers at
a2860c81, the scaled A40 profile, 1024 reserved bytes and the default
launch grouping. Add the native generated application cost once (90 µs).
The host adapter calls the native formula and does no device work.
A plane estimate alone does not establish that a kernel is runnable.
To regenerate with the CPU libraries and compiler available, from the
repository root with src and src/tests on PYTHONPATH, use one worker,
MRLANG_SHORT=1 and MRLANG_WISDOM=0.

```sh
g++ -std=c++17 -O1 -shared -fPIC -Iruntime bench/schedule_card_score.cpp -o "$folder/score.so"
MRLANG_JIT=1 python -m bench.schedule_card_score "$folder/score.so" > "$folder/cpu.json"
for n in 192 256
do
    for g in fourier folds alike lines grid
    do
        jit=0
        case "$g" in folds|grid) jit=1 ;; esac
        MRLANG_JIT=$jit python -m bench.schedule_card_score "$folder/score.so" "$n" "$g"
    done
done > "$folder/a40.jsonl"
```

## Transfer control with forced processor times

For each of 128 development products, keep only the CPU traversal named
`passes`. Enable phase and row plans within the card limits, disable
table fusion and match all 334 sequences by name and the four counts.
The first retained sequence is the baseline. This excludes strips,
parts and other traversals, so it differs from an automatic CPU call.
Use A40 costs unchanged, omitting the common application cost for ranking.
This deliberately tests transfer across targets.

The formula picked the first sequence every time. Counts below are
within 5% of the best retained CPU sequence, out of 128 per run.

| Workers | Run | Score, 11 rounds | Worst loss | First, last 8 | Trial, last 8 | Worst trial loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 104 | 66.6% | 101 | 120 | 36.3% |
| 1 | 2 | 109 | 70.4% | 109 | 118 | 53.2% |
| 4 | 1 | 103 | 70.6% | 106 | 111 | 158.4% |
| 4 | 2 | 97 | 97.3% | 101 | 106 | 134.5% |

Keeping the first and up to two other lowest predictions retained a
sequence within 5% in every case by full-run medians. Selecting by
three rounds and evaluating on the other eight improved coverage but
left large misses. The score alone provides no evidence for changing
CPU policy. See the [shifted fold](cpu-fold-workers.md) for a separate
experiment where traversal and workspace both matter.

## Evaluating named predictions on their own target

For a fixed development manifest and interleaved file with predicted_s
per eligible name, run the following.

```sh
python -m bench.schedule_prediction manifest.json < development.jsonl
```

Strict mode requires all cases and independent numerical checks. Add
`--diagnostic` to list incomplete cases and retain their denominator
without ranking them. Unknown costs cause abstention. An incomplete
method has no aggregate tail estimate. The shortlist oracle isolates
pruning. With five or more rounds, the first three choose among the
shortlist and the rest measure selection loss and loss against the
entire pool. Separate unforced controls and handwritten references
stay outside the named pool. This test needs actual forced card times
to establish ranking quality on the A40.
