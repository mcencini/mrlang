# Did memory polling reverse the trial ranking?

Offline check of #412 comment 8209683043. Match the five development
reruns to their original `dev-j686` rows by ID and input hashes. Hold
the route selected in the repaired run fixed. In each trial subtract
its time from the fastest other candidate's time, checking that the
trial names agree. Positive means the repaired choice was faster.
This compares trial readings only. It does not rescore calls.

## Margins in microseconds

The original and repaired columns each use one start. The middle four
columns use the median of the three **within-start** differences for
that control. The controls match by row and trial names and do not
include input hashes. “Two” means a second encoding was constructed in
advance, “poll” means the driver was polled during the first call, and
“both” combines them.

| Row | Original | Plain | Two | Poll | Both | Repaired |
|---|---:|---:|---:|---:|---:|---:|
| c00-17 | −0.58 | 109.81 | 109.58 | −0.22 | 1.73 | 110.06 |
| c00-42 | −3.64 | 21.92 | 22.04 | −2.08 | −3.27 | 23.12 |
| c00-52 | −1.06 | 10.49 | 10.47 | 13.05 | 14.09 | 10.57 |
| c00-37 | −14.85 | — | — | — | — | 40.35 |
| c11-01 | 1.63 | — | — | — | — | 13.35 |

All 18 unpolled controls selected the repaired choice. Among six polled
starts per row the choice changed three times for c00-17 and five for
c00-42. **None of the six polled starts reproduced c00-52's reversal.**
The narrowest polled lead for kernels there was 12.59 µs. A slower
kernel time alone therefore does not explain that original miss.
Retaining both trial times and the selected name in future development
logs allows this distinction. The two rows without controls cannot
establish a polling effect.

## Which call supplied the peak?

All five records put the cold peak phase after the final public timing
timestamp, by 0.65 to 0.98 seconds. Each combined peak equals the
larger driver peak from the first and watched calls. Only c00-42 needs
the watched value (25.003 to 36 MiB). For c00-17 the first value
dominates (176.110 versus 120 MiB). Recorded order checks the chronology
of these observations. It cannot prove the absence of another thread
or make the watched call reproduce all first-call allocations.

Reproduce from the repository root with Git and Python only.

```sh
git fetch origin f17a9bc4473fdf5c94dc2a0f0df7599687666c5f
python -m bench.schedule_poll_control
python -m unittest bench.test_schedule_poll_control
```

`look` denotes the polling-only control. `same` counts selections
matching the repaired choice. Peak values are bytes.
