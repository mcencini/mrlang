# Choosing a four-worker traversal without timing (#412)

Two development products improved in all ten recordings by switching
from `strips` to `parts` on the same named plan. The four workers could
each take one part, with no increase in reported workspace. This is a
candidate rule for further CPU testing. The evidence comes from just
two distinct products. The rule was developed while inspecting these
measurements and has no independent validation on new shapes.

Run `python -m bench.schedule_worker_ties` to replay the archives.
The offline selector reads no trial or evaluation times. It keeps the
first listed execution unless all these checks pass.

1. The first execution is `strips` and an eligible `parts` execution
   has the identical plan text. The archived part, pass, group leader
   pass and traffic counts agree.
2. There are exactly four parts and four workers.
3. The alternative requires no extra `work_bytes`.

Workspace here is the native plan estimate. A peak memory measurement
would also have to account for the rest of the process. Both products
had zero reported workspace in both executions.

## Repeated measurements

Each cell under a seed divides the `parts` median by the `strips`
median over eleven rounds per name. The coverage column counts products
within 5% of the fastest eligible named median before and after the
rule. Savings project the difference of medians over 40 calls to each
product, including unchanged products at zero gain. They exclude setup,
enumeration, selection overhead and validation. There are no trial calls.

| Recording | Products | 43217 | 43325 | Coverage | Saved ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four 1 | 128 | 0.617 | 0.653 | 101 → 103 | 1.55 |
| Four 2 | 128 | 0.465 | 0.604 | 93 → 95 | 2.31 |
| Original 0 | 62 | 0.636 | 0.476 | 45 → 47 | 2.63 |
| Original 1 | 62 | 0.634 | 0.634 | 42 → 44 | 1.61 |
| Shared 0 | 62 | 0.596 | 0.639 | 38 → 40 | 1.64 |
| Shared 1 | 62 | 0.628 | 0.654 | 39 → 41 | 1.50 |
| Bound 0 | 62 | 0.535 | 0.628 | 38 → 40 | 1.97 |
| Bound 1 | 62 | 0.599 | 0.653 | 38 → 40 | 1.56 |
| Passive 0 | 62 | 0.744 | 0.927 | 43 → 45 | 1.54 |
| Passive 1 | 62 | 0.880 | 0.859 | 42 → 44 | 1.16 |

The [two earlier named sweeps](cpu-named.md) use a different probe
digest and include a separately measured unnamed execution. Across
the four switched comparisons the ratios to that control were
0.445–0.656. The [original trial order](cpu-trial-order.md) and
[worker control](cpu-worker-control.md) recordings share a later
probe and contain only products with more than three eligible names.
Each comparison stays within a recording. The two switches won
188 of 220 paired rounds in total, at least seven of eleven for
each product and recording. The recordings reuse products and runtime
state within rounds. These counts do not represent independent draws.

## Why keep both checks?

Starting with the same-plan restriction, remove each check in turn.
Count a harm when the chosen median exceeds 1.05 times the first
listed median. Counts cover ten recordings of the same six eligible
pairs. The two checks reduce coverage gains along with risk.

| Checks | Switches | Harms | Worst ratio | Coverage gain summed across recordings |
| --- | ---: | ---: | ---: | ---: |
| Neither | 60 | 6 | 1.618 | 44 |
| No extra workspace | 40 | 4 | 1.618 | 29 |
| One part per worker | 40 | 2 | 1.461 | 35 |
| Both | 20 | 0 | 0.927 | 20 |

With three parts and zero workspace, 43219 lost 61.8% in original 1.
With four parts, 43285 needed 12,800 more bytes and lost 46.1% in
bound 0. The archive cannot separate the effects of workspace,
execution shape and runtime noise.

## Same products with billed trial blocks

Reuse [the payback accounting](cpu-worker-payback.md) on just 43217
and 43325. Match fixed or rotating adaptive trials to the opposite
original recording. Even picking the best shortlisted name with
evaluation knowledge recovers exactly the savings above before billing
the trial block. At 40 calls the two timer blocks together cost
24.50–43.28 ms per comparison, leaving the oracle 22.74–41.67 ms
behind the first named baseline. The admission rule in #787 skipped
both products at that horizon. These exploratory results concern the
archived CPU implementations only. No planner, runtime or campaign
settings change.
