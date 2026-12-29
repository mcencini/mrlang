# From plan decisions to a suite report

This [#412 producer example](https://github.com/mcencini/mrlang/issues/412#issuecomment-8184089589)
uses invented times and needs no device. Run from the repository root in Bash.

```bash
work=$(mktemp -d)
python -m bench.schedule_example --manifest > "$work/manifest.json"
python -m bench.schedule_example > "$work/rows.jsonl"
python -m bench.schedule_trace --jsonl "$work/rows.jsonl"
python -m bench.schedule_evaluation "$work/manifest.json" < "$work/rows.jsonl" | python -m json.tool
```

The trace explains each choice. The evaluator reads the same input independently.
In the first case, trials pick `wide`. Fresh rounds put its median at 1.04 ms
against 1.00 ms for `small`, so `picked_vs_best` is about 0.04. The selected
plan also passes the handwritten comparison. The `over_budget` candidate
`oversized` stays in the trace and has no timing.

The second case has only refusals, one `not_compiled` and one unnamed
`not_representable`. Its gap is unknown. Expect `expected=2`, `complete=1`,
`within_5pct=1`, no missing cases and both `point3` and `point4` false.
The refused case still counts. Removing its row would put it in
`missing_cases` without changing the denominator.

## Writing a timing file

Fix the manifest's `cases` and its `handwritten` subset before timing.
Use one target, library build, split and plan parent per file. Include the
input, direction, precision, memory budget and build identity in each `case`.
Emit one JSON object per line per automatic choice, with no header.

- Copy `case` exactly from the manifest. Set `level` to `plan` and keep
  `parent` fixed. Report the automatic `decision` and `selected` name.
  With no winner use `"decision": "none"` and `"selected": null`.
- Include all `candidates` with `name` and `state`. Names must be unique
  among eligible plans. Give a `reason` for each refusal. Only an
  unrepresentable plan may have an empty name. Use JSON null for unknown
  counters such as `moved_bytes`, `work_bytes`, `peak_bytes` and `launches`.
  Additional kernel attributes can travel with the candidate.
- `trial_ms` maps each tried name to a single time. Give a `skip_reason`
  when empty. If supplied, `shortlist` includes every tried name. Only
  eligible names may appear in these fields or `evaluation_ms`.
- `evaluation_ms` maps each eligible name to fresh, independently forced
  times in round order, including plans outside the shortlist. Use equal
  numbers of rounds, at least two. Never reuse trial times. Record image
  failures in `wrong_results` as a map from name to reason. Keep the
  original selection even if wrong. Failed plans lose their timings in
  the trace and the case cannot pass point 3. Use `{}` only after all
  checks succeed. Omit the field for unknown checks.
- For each handwritten comparison, interleave the reference on the same
  input for at least three rounds. Set `reference.paired` true and supply
  `reference.ms` in corresponding order. Point 4 requires `image_ok` true
  at single precision, `peak_measured` true with `picked_peak_bytes` no
  larger than `peak_bytes` under the same measurement scope, and a median
  paired time ratio at most one plus its median absolute deviation. These
  fields belong to `reference`. Unknown evidence cannot pass.

## Separately timed controls

The producer in #436 interleaves `unforced` (the general passes without
a requested name) and `called` (a plain operator call) with the named
executions. The CPU development files in #433 call the first of these
`automatic`. Neither control competes in the named set. Each successful
control has a median time. On complete cases, `vs_best_named` divides
that median by the fastest named median and subtracts one.
`paired_vs_selected` instead divides by the selected name within each
round, then takes the median and subtracts one. `scatter_mad` gives
the median absolute deviation of those ratios. Negative differences
mean the control was faster. Failed controls retain their reason.
A partial enumeration or missing independent image check prevents
reporting these gaps. Replays of hypothetical choices exclude the
original controls and reference peaks.
