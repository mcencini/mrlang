# Proposed second schedule validation

[Issue #412](https://github.com/mcencini/mrlang/issues/412) and the
[first verdict](https://github.com/mcencini/mrlang/issues/412#issuecomment-8192462900)
motivate this design. It does not amend v1. The first draw is spent. No v2
draw, configuration freeze or device run is part of this proposal.

## What should transfer?

Separate three questions. Can the ordinary call find the fastest measured
route within budget? Can generated plans match the old code? Does either
result transfer across workloads and devices? A handwritten selection can
answer the first question without answering the second.

1. **Shape and coil effects.** Use two fresh spatial sizes crossed with two
   coil counts. Keep spatial seeds fixed between coil counts and share the
   corresponding maps for common coils. Use the same normalized sampling
   recipe across sizes. Log the actual line counts. A spatial change also
   changes the realized sampling mask. Compare within each pair of matched
   directions, without claiming four independent replications. Run the same
   56 directions as v1 in each cell. Use the original 45 IDs for the search
   subset. The real filter ignores coils. Report it once per size as a
   sensitivity check in addition to the complete table.
2. **Composition.** Before the freeze, agree on a generation grammar, shape
   constraints and an independent numerical reference. The judge will exclude
   compositions already measured by either team using canonical operator
   graphs, with axis order and reduction ownership preserved. Use a separate
   suite of at least 20 fresh directions spanning multiple families. Balance
   forward, adjoint and normal operations where defined. Include the public
   ShotSense path with its actual selection and the equivalent factor product
   as a diagnostic only. A forced factor product cannot certify the public
   call. If no independent reference exists, mark the direction unresolved.
3. **Hardware.** Repeat a predeclared balanced subset on the 4060 within
   its own budget. Select the subset before the A40 results and keep paired
   A40 rows. Freeze the same policy with device-local calibration. State how
   many cases were infeasible. Report the two devices separately. Synthetic
   HIP and Metal resource sweeps only test the accounting assumptions.

### Draw and lock

Publish the feasible domains, exclusion ledger, number of cases per family,
sampling method, reference tolerances, fixed budgets and outcome rules before
collecting anything. Exclude known development sizes and v1 sizes. Respect
the transforms' divisibility and capacity requirements without examining
candidate schedules. Freeze the exact commit, binaries, build options, trial
policy, calibration procedure, generator, driver and scorer. Only then should
the judge draw uniformly without replacement within strata using a fresh
recorded random seed, publish the immutable manifest before execution and
retain all directions. If the domain is insufficient, report the gap before
drawing. Never substitute cases on a failure. No peeking or second attempt.

### Collection

Extend the existing producer in coordination with its owner. Keep its cold
wisdom reset and record retained state between directions. Retain the actual
first output for a separate same-encoding check if needed. A warm image
cannot establish first-call correctness. Use relative L2 distance below
2e-6 for the v1 suite. For zero reference norm require an exact zero result.
Store both numerical distances, including nonfinite failures.

Keep first-call time and peak separate. Record warm end-to-end wall time in
nine independent-of-selection shuffled rounds after two warm-ups. Synchronize
at both boundaries. Log the order and three labelled peak readings per route
including output and native scratch. Use the middle reading and flag any
spread. Never subtract host overhead. Separately log matched plan identity,
host and device diagnostics. Keep distinct the ordinary call, handwritten
reference, separate kernels and each generated plan. Record plan identities
before filtering, workspace estimate, rejection stage and reason, shortlisted
IDs, actual trial rounds, final comparison set, chosen ID and cache provenance.

### Proposed gates

Preserve the strict larger of handwritten and rules warm peaks, in bytes.
Apply it to the ordinary call and all comparators. Use hand alone only when
no rules plan exists. A missing rules measurement is unresolved. Report +1%
separately. Score medians of raw rounds against the fastest correct observed
eligible candidate, including hand and separate kernels. Report ordinary vs
generated and generated vs hand separately. Show any scope without a generated
route. Keep all missing, incorrect, refused and over-180-second rows in the
denominator. A 300-second collection watchdog cannot extend scoring time.
Flag wrong forced outputs even when never selected.

For the shape suite require at least 54/56 and 43/45 per cell and at least
95% overall. For the fresh composition suite require at least 95% independently.
For both, no valid ratio may exceed 1.20. No correctness or data-integrity
failure may be silently waived. Keep transfer exploratory unless a device
specific gate and denominator were also frozen. Never use a pooled win to
override a failed cell. Report actual exclusions and all failure IDs.

## Independent preflight

Use one externally pinned JSON manifest per device and suite. It contains
`frozen` (the expected constant header fields), ordered `draws` (each with
`size`, `coils`, `seed`) and ordered `cases` (each with `group`, zero-based
`ordinal`, `way`, boolean `subset`). Include at least `commit`, `card`,
`groups_sha256`, `script_sha256` and `libraries_sha256` in `frozen`. Include
the expected driver, tolerance, time limits and calibration identity wherever
known. Keep these fields disjoint from draw and case metadata. Verify archive
digests independently before reading. Do not derive expected IDs from results.

```sh
python -m bench.schedule_integrity manifest.json draw0.jsonl.gz draw1.jsonl.gz
```

Supply one file per draw in order. The format is the
[raw v1 producer](https://github.com/mcencini/mrlang/blob/11043f52/bench/schedule_data/frozen/frozen.py)
with an optional `first.off_same_encoding` for the first image only.
The checker rejects inconsistent identities, missing or duplicate rows,
invalid rounds and altered medians. A restart record needs manual reconciliation
against the original records before scoring. A nonempty flagged list gives
a nonzero exit status and preserves the denominator. This tool does not
score speed, verify binaries from hashes alone, or infer missing device data.
