# When do four-worker CPU trials pay for themselves? (#412)

On the 62 CPU development products from the [worker timer study](cpu-worker-timer.md),
even the fastest shortlisted plan after a full trial block could not
recover its cost within 40 calls on any product. This measures one
specific trial procedure. It excludes planning, correctness checks
and persistence across unrelated products.

Run `python -m bench.schedule_worker_payback` to replay the existing
CPU archives. Charge each product its own measured wall time for all
nine adaptive timers, including warmups, even when the default wins.
The gain in milliseconds over using the first plan is

    remaining calls × (default time − selected time) − trial wall time.

Use opposite-process eleven-round medians for evaluation. The clear
rule switches only if the minimum winner's median beats the default's
minimum. The oracle pays the same bill and always picks the fastest
shortlisted name in the evaluation process. It bounds returns to
running that entire block on every product.

## Testing an admission rule

Assume three previous default calls are already available from useful
work. Approximate their median by the source process's isolated default
samples from the trial order study. Admit if a hypothetical 5% saving
on remaining calls would cover nine nominal one-millisecond samples.
The duration is a target, not a guaranteed minimum. Neither evaluation
times nor the adaptive trial records enter admission. Skips keep the
default at zero incremental cost. This is a retrospective test on
reused development products.

Each cell gives total **net milliseconds saved** over using the default
for every product. Negative entries mean extra time. Fixed and rotating
are two orders of the same three plans.

| Calls per product | Source | Order | Always clear | Always oracle | Admitted / 62 | Admitted clear |
|---:|---:|---|---:|---:|---:|---:|
| 40 | 0 | Fixed | −892 | −870 | 0 | 0 |
| 40 | 0 | Rotating | −902 | −881 | 0 | 0 |
| 40 | 1 | Fixed | −1,101 | −1,094 | 0 | 0 |
| 40 | 1 | Rotating | −1,004 | −1,001 | 0 | 0 |
| 1,000 | 0 | Fixed | −767 | −211 | 8 | 84 |
| 1,000 | 0 | Rotating | −739 | −222 | 8 | 226 |
| 1,000 | 1 | Fixed | −810 | −627 | 6 | 114 |
| 1,000 | 1 | Rotating | −615 | −535 | 6 | 132 |

At 1,000 calls the admitted rule gained in aggregate, but only one
to three products individually recovered the full cost in each arm.
At 500 calls two arms lost 17 ms each. At 5,000 calls one still lost
146 ms. Keep this rule offline. The evidence supports counting expected
reuse and the entire trial bill when comparing procedures. It does
not establish a safe production switch threshold or a GPU policy.
