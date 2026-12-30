# Does the first timing screen retain a competitive route?

CPU control for #412 and #665, complementary to [final ranking](schedule-public-transfer.md).
The development archive has 48 starts with more than four timed candidates.
Six lack public K timings (both starts of c00-29, c00-31 and x-19).
Keep the other 42 and all 236 of their timed candidates.

Run #665 e6822e67 `_in_turns` with the native CPU `near` filter, injecting
milliseconds converted to seconds into `_best`. Ignore the patience clock
and final ranking. Success requires at least one route admitted to detailed
timing to meet the peak cap and be within 5% of the fastest eligible public
median in the **other start**, using the same definitions as #670.

| First reading | Retry policy | Missed starts | Extra three-reading batches |
|---|---|---:|---:|
| public | none | 0 | 0 |
| public | below 2 ms (#665) | 0 | 80 |
| public | all | 0 | 236 |
| public | below 2 ms outside first four | 0 | 16 |
| stored trial | none | 2 | 0 |
| stored trial | below 2 ms (#665) | 0 | 80 |
| stored trial | below 2 ms outside first four | 0 | 16 |

These counts hold in every round combination. For public timings take
each four of nine rounds and each possible first reading (504 combinations).
For the stress test substitute the recorded trial time as the first reading
and try each three of nine public rounds (84 combinations). The recorded
times mix screen and final measurements. The original first readings are
unavailable. The two misses are start 2 of c10-01 (planes 4, 0.452 ms)
and c01-52 (launches 8, 0.579 ms). Disabling retries reproduced the same
single-reading counts as main 78dabbe1 on both inputs.

Retrying only those initially ranked fifth or worse recovers both with
64 fewer batches, but would require deferring calls and could favor noisy
challengers. Each extra batch in #665 includes two preliminary calls as
well as the three timed calls. This replay measures neither cost nor
device behavior. The combinations overlap and the archive was selected
for development. For a live check, log first readings, retries and survivors
separately before considering a narrower policy.

Use the CPU call extension with #665 sources. Run from this checkout.

```sh
git fetch origin bd8068907db63f0e49f72a46b45901e9603fc35a
git fetch origin pull/665/head
git worktree add --detach ../screen665 e6822e6782d33e3f0c92261c02f3e1e9ec021227
PYTHONPATH=../screen665/src python -m bench.schedule_screen_survival > screen.jsonl
python -m unittest bench.test_schedule_screen_survival
```

Each mode counts combinations (`total`), failures (`miss`), admitted routes
(`retimed`) and extra batches (`repeat`, omitted for zero). Divide each
count by its mode's total before summing across starts.
